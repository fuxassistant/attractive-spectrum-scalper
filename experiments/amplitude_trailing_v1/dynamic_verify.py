"""Native path, daily risk and coverage checks of frozen programmable exit rules."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from spectrum.market.calendar import MarketCalendar

from .verify import NS, Checks, ROOT, _native, _sources, _sha


def fixed_reference(t,m,support,risk,initial_stop,target,rule,latency,fee):
    deadline=540*NS
    cadence=int(rule.clock_s*NS)
    amend=None; close=None; why=7; stop=initial_stop; peak=trough=0.; peak_at=0; wave=False
    improvements=0; pos=0; now=0; deepest=0.; giveback=0.
    decisions=iter(range(cadence,deadline+1,cadence)) if rule.kind else iter(())
    next_decision=next(decisions,None)
    while now<=support:
        pos=t.searchsorted(now,side='right')-1
        mark=int(m[pos])
        if mark>peak:
            peak,peak_at,trough=mark,now,mark
        trough=min(trough,mark)
        wave |= (peak-trough>=.30*risk and mark-trough>=.20*risk)
        deepest=min(deepest,mark);giveback=max(giveback,peak-mark)
        if now==deadline or now==close:
            return np.array([1,(mark-fee)/10,-deepest/10,giveback/10,now/NS,improvements,why,stop])
        if close is None:
            hit=3 if mark>=target else (12 if improvements else 4) if mark<=stop else None
            if hit is not None:
                if now+latency<deadline:
                    close,why=now+latency,hit
                else:
                    close=deadline
                amend=None
            elif amend is not None and now==amend[0]:
                if amend[1]<=mark-1 and amend[1]>stop:
                    stop=amend[1]; improvements+=1
                amend=None
        if now==next_decision:
            next_decision=next(decisions,None)
            if close is None and amend is None and peak-fee>=rule.activation_r*risk:
                window=int(rule.window_s*NS); left=t.searchsorted(max(0,now-window),side='right')-1
                recent=m[left:pos+1]; allowed=True
                if rule.kind==2:
                    proposed=fee+rule.distance*(peak-fee)
                elif rule.kind==3:
                    proposed=recent.min()-rule.distance*risk
                elif rule.kind==6:
                    proposed=peak-np.clip(rule.distance*np.ptp(recent),.25*risk,1.5*risk)
                else:
                    proposed=peak-rule.distance*risk
                    if rule.kind==4:
                        allowed=now-peak_at>=window
                    elif rule.kind==5:
                        allowed=wave
                if rule.floor_r>=0:
                    proposed=max(proposed,fee+rule.floor_r*risk)
                tick=math.ceil(proposed-1e-9)
                if allowed and stop<tick<=mark-1:
                    amend=(now+latency,tick)
        events=[deadline]
        if next_decision is not None: events.append(next_decision)
        if close is not None: events.append(close)
        if amend is not None: events.append(amend[0])
        if pos+1<len(t): events.append(t[pos+1])
        now=min(v for v in events if v>now)
    return np.array([0,np.nan,np.nan,np.nan,np.nan,improvements,9,stop])


def native_samples(paths,search,check):
    sources=_sources({'start_date':'2025-10-01','end_exclusive':'2026-03-01'})
    rules=pd.read_csv(search/'rules.csv').set_index('rule_id');cal=MarketCalendar()
    samples=0
    for date in ['2025-10-01','2025-12-19','2026-02-02']:
        f=pd.read_parquet(paths/(date+'.parquet')); f=f[f.entry_status==1]
        with np.load(paths/(date+'.npz')) as archive:
            refs,ts,marks,support=(archive[k] for k in ['refs','t','mark','support'])
        with np.load(search/(date+'.npz')) as archive:
            values,ids=archive['values'],archive['ids']
        index_of={v:i for i,v in enumerate(ids)}
        selected=pd.concat([f.groupby(['entry_mode','side']).sample(n=2,random_state=52),
                           f.loc[[k for k in f.index if support[k]<540*NS]].head(3)]).drop_duplicates('entry_id')
        for i,row in selected.iterrows():
            origin=int(row.decision_ns);start=origin+int(row.entry_offset_ns)
            raw=_native(ROOT/sources[date]['market']/'quotes.parquet',start,cal,0,545)
            if raw is None:
                check('raw_anchor',False,dict(date=date,id=int(row.entry_id)));continue
            t,b,a,_=raw; cut=np.searchsorted(t,start+540*NS,side='right')
            t=t[:cut].copy();t-=start
            p=(b[:cut] if row.side==1 else a[:cut]); m=np.rint((p-row.entry_price)*row.side*10).astype(int)
            keep=np.r_[True,m[1:]!=m[:-1]];t[0]=0
            packed_t,packed_mark=ts[refs[i]:refs[i+1]],marks[refs[i]:refs[i+1]]
            ctx=dict(date=date,id=int(row.entry_id))
            check('compressed_clock',np.array_equal(t[keep],packed_t),ctx)
            check('compressed_signed_mark',np.array_equal(m[keep],packed_mark),ctx)
            expected_support=min(540*NS,int(raw[0][-1])-start)
            check('support_boundary',expected_support==support[i],ctx)
            rule_pool=[0,379]+[int(g.index[len(g)//2]) for _,g in rules[rules.kind!=0].groupby('kind')]
            for target_n,frac in enumerate([.5,.85,1.25,8.]):
                edge=row.lower if row.side==1 else row.upper
                target=round((round(float(np.rint((edge+row.side*frac*row.width)/.1))*.1,8)-row.entry_price)*row.side*10)
                stop=round((row.stop_level-row.entry_price)*row.side*10)
                for rid in sorted(set(rule_pool)):
                    expected=fixed_reference(t[keep],m[keep],expected_support,row.risk_unit*10,stop,target,rules.loc[rid],100_000_000,3.)
                    got=values[index_of[row.entry_id],target_n,rid]
                    check('native_exit_fields',np.isclose(got,expected,atol=4e-5,rtol=1e-6,equal_nan=True),{**ctx,'rule':rid,'target':frac})
            samples+=1
    return samples


def tail(values):
    x=np.sort(np.asarray(values))
    # Fractional sample at the boundary defines the empirical worst-decile expectation.
    n=len(x)*.1; full=int(n); rem=n-full
    return float(np.quantile(x,.1)),float((x[:full].sum()+rem*x[full])/n)


def verify(paths,search,out):
    check=Checks()
    freeze=json.loads((search/'frozen.json').read_text()); protocol=json.loads((search/'evaluation_protocol.json').read_text())
    receipt=json.loads((search/'evaluation_receipt.json').read_text())
    for name,key in [('evaluation_ledger.parquet','ledger'),('evaluation_summary.csv','summary'),('evaluation_protocol.json','protocol')]:
        check('evaluation_receipt_sha',_sha(search/name)==receipt[key])
    check('frozen_prior',max(freeze['training_dates'])<'2026-03-01' and min(protocol['dates'])>max(freeze['training_dates']))
    check('data_period',max(protocol['dates'])<'2026-05-01')
    check('sealed_config_hash',_sha(search/'frozen.json')==protocol['freeze'])
    sample_count=native_samples(paths,search,check)
    y=pd.read_parquet(search/'evaluation_ledger.parquet')
    keys=['date','origin_id','latency','fee','role'];check('unique_ledgers',~y.duplicated(keys))
    check('known_cash',y.known.eq(y.net.notna()))
    check('missing_entry_status_only_ineligible',y.eligible.eq(y.entry_status.notna()))
    check('no_fill_zero',y.loc[y.entry_status.isin([0,3])|~y.eligible,['net','mae','giveback']].eq(0).all(axis=None))
    check('entry_unknown_missing',y.loc[y.entry_status.eq(2),'net'].isna())
    check('forced_time',y.hold_s.dropna().between(0,540))
    # Fills were frozen at the original order latency before changing exit-only latency or fee.
    by=y.groupby(['date','origin_id'],sort=False)
    check('frozen_entry_status',by.entry_status.nunique(dropna=False).eq(1))
    check('frozen_entry_id',by.entry_id.nunique(dropna=False).eq(1))
    one=y.drop_duplicates(['date','origin_id']).sort_values('origin_id')
    check('nonoverlap_slots',np.diff(one.origin_id.to_numpy())>=720)
    check('all_schedules',one.groupby('date').size().eq(101))
    hard=y[y.role.eq('matched_hard')][keys[:-1]+['net']].rename(columns={'net':'hard'})
    y=y.merge(hard,on=keys[:-1],validate='many_to_one')
    y['d']=y.net-y.hard; y['strict']=y.entry_status.eq(1)&(y.net>=.5*y.risk_unit-1e-6)&(y.mae<=.75*y.risk_unit+1e-6)&(y.giveback<=y.risk_unit+1e-6)
    y['favorable']=y.entry_status.eq(1)&(y.net>1e-6)&(y.mae<=1.5*y.risk_unit+1e-6)&(y.giveback<=2*y.risk_unit+1e-6)
    y['stress']=y.net.where(y.known,-y.risk_unit)
    fund=[]; tail_rows=[]
    claimed=pd.read_csv(search/'evaluation_summary.csv').set_index(['role','latency','fee'])
    for key,g in y.groupby(['role','latency','fee']):
        v=claimed.loc[key]
        d=g.groupby('date').agg(net=('net','sum'),delta=('d','sum'),unknown=('net',lambda c:c.isna().sum()),stress=('stress','sum'))
        check('reported_totals',np.isclose([g.known.sum(),g.d.count(),g.net.sum(),g.d.sum(),g.strict.sum(),g.favorable.sum()],
             [v.known,v.pairs,v.known_net,v.delta,v.strict,v.favorable],atol=.002,rtol=1e-7),dict(role=key[0],lat=key[1]))
        rnd=np.random.default_rng(1234)
        reps=d.delta.to_numpy()[rnd.integers(0,len(d),(10000,len(d)))].sum(1)
        check('reported_date_bootstrap',np.isclose(np.quantile(reps,[.025,.975]),[v.delta_lo,v.delta_hi],atol=.002,rtol=1e-7))
        for scenario,s in [('known_component',d.net),('unknown_charged_one_R',d.stress),('WAIT',d.net*0)]:
            q10,es=tail(s); tail_rows.append(dict(role=key[0],latency=key[1],fee=key[2],scenario=scenario,
                days=len(s),complete_days=len(s) if scenario=='WAIT' else int(d.unknown.eq(0).sum()),
                days_with_unknown=0 if scenario=='WAIT' else int(d.unknown.gt(0).sum()),
                mean_day=s.mean(),median_day=s.median(),minimum_day=s.min(),q10_day=q10,expected_shortfall_10pct=es))
        fund.extend(d.reset_index().assign(role=key[0],latency=key[1],fee=key[2]).to_dict('records'))
    result={**check.record(),'native_samples':sample_count,'frozen_roles':protocol['roles'],
      'conditioning':'Initial native entries and signed marks are the same across exit-latency / fee stress scenarios.',
      'coverage':'Complete-case paired daily gain and bootstrap represent observed components on dates with censored attempts.',
      'frozen_selection':'Ranked conditional known-fill advantage minus one date-level SE; no explicit CVaR/quantile objective.'}
    out.mkdir(parents=True,exist_ok=False)
    (out/'dynamic_independent.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    pd.DataFrame(tail_rows).to_csv(out/'daily_downside.csv',index=False);pd.DataFrame(fund).to_csv(out/'coverage_days.csv',index=False)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('paths',type=Path);p.add_argument('search',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();r=verify(a.paths,a.search,a.out);print(json.dumps(r,indent=2));raise SystemExit(r['status']!='PASS')
