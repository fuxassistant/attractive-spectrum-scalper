"""Independent causal signal, market-arrival and economic audit of passive entry policies."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .profit_verify import _path_at, _flow_at
from .quote_null_verify import reconstruct
from .verify import Checks, NS, ROOT, _entry, _order, _sha, _sources


def native(study, rawlabels, policy, dates, out):
    if not dates or max(dates)>='2026-03-01':
        raise ValueError('Sample only independent development dates')
    src=_sources({'start_date':min(dates),'end_exclusive':'2026-03-01'})
    check=Checks();kinds=Counter();source_hashes={}
    for dt in dates:
        source=src[dt];quote=ROOT/source['market']/'quotes.parquet';flow=ROOT/source['features']/'features.parquet'
        source_hashes[dt]=dict(quote=_sha(quote),flow=_sha(flow),projection=_sha(policy/'x'/(dt+'.parquet')))
        check('quote_sha',source_hashes[dt]['quote']==source['market_payloads']['quotes.parquet'])
        quotes=pd.read_parquet(quote,columns=['available_ns','bid_nano','ask_nano','epoch','valid'])
        t,_,_,st,en,_=reconstruct(quotes,dt,'real')
        b=quotes.bid_nano.to_numpy()/NS;a=quotes.ask_nano.to_numpy()/NS
        feat=pd.read_parquet(flow,columns=['available_ns','epoch','admissible']).sort_values('available_ns',kind='stable')
        ft=feat.available_ns.to_numpy();fe=feat.epoch.to_numpy();fa=feat.admissible.to_numpy()
        ep=quotes.epoch.to_numpy()
        day=study/'days'/dt
        origins=pd.read_parquet(day/'origins.parquet').set_index('origin_id')
        fields=['entry_id','entry_mode','origin_id','side']
        contracts=pd.read_parquet(day/'entries.parquet',columns=fields).set_index('entry_id',drop=False)
        raw=pd.read_parquet(rawlabels/'days'/(dt+'.parquet'))
        marker=raw[raw.method=='market'].set_index('entry_id')
        x=pd.read_parquet(policy/'x'/(dt+'.parquet'))
        samples=x[x.gate=='OBSERVED'].groupby(['side','entry_mode','flow_known'],dropna=False).head(4)
        extra=set(samples.entry_id)
        for r in x.itertuples(index=False):
            o=origins.loc[r.origin_id];ctx=[dt,int(r.origin_id),r.entry_mode]
            if not o.eligible:
                check('ineligible_mask',r.entry_id==-1 and r.gate=='INELIGIBLE' and r.gate_ns==-1,ctx)
                continue
            q=contracts.loc[r.entry_id]
            side=1 if o.position_frac<=.5 else -1
            check('nearest_side_planned',side==q.side and q.entry_mode==r.entry_mode,ctx)
            plan=_order(o,q);origin=int(o.decision_ns)
            i=t.searchsorted(origin,'right')-1;seg=st.searchsorted(i,'right')-1
            if seg<0 or i<st[seg] or i>=en[seg]:raise ValueError('Origin outside independent tape')
            left=max(st[seg],t.searchsorted(origin-32*NS,'left')-1)
            right=min(en[seg],t.searchsorted(origin+130*NS,'right'))
            block=t[left:right]
            ix=np.flatnonzero(np.r_[block[1:]!=block[:-1],True])+left
            tape=(t[ix],b[ix],a[ix])
            status,reason,clock=_entry(*tape,origin,plan,120*NS,0)
            group='UNOBSERVED' if status=='UNKNOWN' else 'NO_SIGNAL'
            if clock is not None:
                group='OBSERVED' if clock+100_000_000<=origin+120*NS else 'AFTER_ORDER_DEADLINE'
            check('zero_lag_gate_class',r.gate==group,ctx);kinds[group]+=1
            if group!='OBSERVED':continue
            market=marker.loc[r.entry_id];h=t.searchsorted(clock,'right')-1;f=ft.searchsorted(clock,'right')-1
            risk=max(.5,.25*o.width);now=a[h] if side==1 else b[h];mid=(a[h]+b[h])*.5
            check('decision_precedes_market',market.status==2 or (market.status==1 and market.fill_ns==clock+100_000_000),ctx)
            check('quote_exactly_at_gate',r.gate_ns==clock and r.quote_ns==t[h] and r.gate_ask==a[h] and r.gate_bid==b[h],ctx)
            check('known_flow_asof',np.array_equal([ft[f] if f>=0 else -1,
                 f>=0 and fe[f]==ep[h] and fa[f] and clock-ft[f]<=2*NS],[r.flow_record_ns,r.flow_known]),ctx)
            signed=(mid-o.lower)/o.width if side==1 else (o.upper-mid)/o.width
            expected=[side,(side*(plan.target-now)-.3)/risk,side*(now-plan.stop)/risk,signed,
                      (a[h]-b[h])/risk,(clock-origin)/(120*NS),1-(clock-origin)/(120*NS)]
            check('risk_price_timing',np.isclose(expected,[r.side,r.room_r,r.stop_r,r.signed_position,
                  r.spread_r,r.signal_age,r.left_ttl],atol=1e-8,rtol=0),ctx)
            end=tape[0].searchsorted(clock,'right')
            prefix=tuple(z[:end] for z in tape)
            check('signal_prefix_survives_future_deletion',_entry(*prefix,origin,plan,120*NS,0)[2]==clock,ctx)
            obs=_path_at(prefix,clock,side,risk);obs.pop('path_spread')
            if r.entry_id in extra:obs.update(_flow_at(flow,clock,side,ep[h]))
            for key,v in obs.items():check('prefix_'+key,np.isclose(v,getattr(r,key),atol=1e-8,rtol=0,equal_nan=True),ctx)
        for r in raw[raw.status==1].itertuples(index=False):
            i=t.searchsorted(r.fill_ns,'right')-1;j=t.searchsorted(r.fill_ns+10*NS,'right')-1
            m=(a[i]+b[i])*.5;half=r.side*(r.fill_px-m);seg=st.searchsorted(i,'right')-1
            good=(r.fill_ns+10*NS<=t[-1] and seg>=0 and j<en[seg] and t[j]>=r.fill_ns+5*NS)
            post=r.side*((a[j]+b[j])*.5-m) if good else np.nan
            check('native_signed_fill_to_mid',np.isclose([r.hard_halfspread,r.trail_halfspread],half,atol=1e-8),dt)
            check('native_10s_mid_markout',np.isclose([r.hard_post10,r.trail_post10],post,atol=1e-8,equal_nan=True),dt)
    summary=dict(**check.record(),population=dict(kinds),dates=dates,source_sha=source_hashes)
    out.mkdir(exist_ok=True,parents=True);(out/'passive_signal_audit.json').write_text(json.dumps(summary,indent=2))
    return summary


def evaluation(rawlabels,policy,out):
    check=Checks();rp=policy/'report'
    fr=json.loads((policy/'frozen.json').read_text()); seal=json.loads((policy/'actions_seal.json').read_text())
    protocol=json.loads((policy/'projection_protocol.json').read_text())
    report=json.loads((rp/'receipt.json').read_text())
    for file,field in [('frozen.json','frozen'),('x_seal.json','x'),('eval_actions.parquet','selected'),('eval_forecasts.parquet','forecasts')]:
        if _sha(policy/file)!=seal[field]:raise ValueError('Policy seal changed '+file)
    if _sha(policy/'actions_seal.json')!=report['seal'] or _sha(rawlabels/'complete.json')!=report['evaluation']:
        raise ValueError('Missing evaluator provenance')
    dates=protocol['evaluation']
    if max(fr['dates'])>=min(dates) or max(dates)>='2026-05-01':raise ValueError('Chronology mismatch')
    digests=json.loads((rawlabels/'complete.json').read_text())
    x=pd.concat([pd.read_parquet(policy/'x'/(dt+'.parquet')) for dt in dates],ignore_index=True)
    dec=pd.read_parquet(policy/'eval_actions.parquet');fcast=pd.read_parquet(policy/'eval_forecasts.parquet')
    frames=[]
    for dt in dates:
        path=rawlabels/'days'/(dt+'.parquet')
        if _sha(path)!=digests[dt]:raise ValueError('Mutated result '+dt)
        frames.append(pd.read_parquet(path))
    labels=pd.concat(frames,ignore_index=True)
    if labels.duplicated(['entry_id','method']).any():raise ValueError('Duplicate economic key')
    raw=labels.set_index(['entry_id','method']);ref=pd.read_csv(rp/'accounts.csv')
    ref=ref[ref.extra_fee==0].set_index(['mode','role'])
    economics=pd.read_csv(rp/'execution_decomposition.csv').set_index(['mode','role'])
    hr=pd.read_csv(rp/'fully_observed_hours.csv')
    hr=hr[hr.extra_fee==0].set_index(['mode','role','scope'])
    support=pd.read_csv(rp/'native_clock_support.csv').set_index(['date','utc_hour'])
    source=_sources({'start_date':min(dates),'end_exclusive':'2026-05-01'})
    measured={}
    for dt in dates:
        qfile=ROOT/source[dt]['market']/'quotes.parquet'
        native_q=pd.read_parquet(qfile,columns=['available_ns','bid_nano','ask_nano','epoch','valid'])
        t,_,_,st,en,_=reconstruct(native_q,dt,'real')
        start=pd.Timestamp(dt,tz='UTC').value
        for hour in range(21):
            clk=start+hour*3600*NS;end=clk+3600*NS
            i=t.searchsorted(clk,'right')-1;j=t.searchsorted(end,'right')-1
            seg=st.searchsorted(i,'right')-1
            valid=i>=0 and j>=i and seg>=0 and j<en[seg] and end<=t[-1] and clk-t[i]<=5*NS and end-t[j]<=5*NS
            check('raw_hour_support',support.loc[(dt,hour),'raw_hour_complete']==valid,[dt,hour])
            measured[(dt,hour)]=valid
    check('reported_checksums',[_sha(rp/(k+'.csv'))==h for k,h in report['tables'].items()])
    events=[]
    for mode in ('touch','return'):
        z=x[x.entry_mode==mode].merge(dec[dec.entry_mode==mode],on=['entry_mode','date','entry_id','origin_id','gate','gate_ns','risk'],
                                       validate='one_to_one',sort=False)
        if len(z)!=len(x[x.entry_mode==mode]):raise ValueError('Unmatched policy decision')
        fm=fcast[fcast.entry_mode==mode];cat=fr['arm_catalog'];hour=((z.origin_ns//(3600*NS))%24).to_numpy()
        continuous=np.array([measured[(d,h)] for d,h in zip(z.date,hour)])
        menu=labels[labels.entry_mode==mode].copy()
        menu['complete']=np.isfinite(menu[['hard_net','trail_net']]).all(axis=1)
        by_id=menu.groupby('entry_id').complete.all()
        complete=by_id.reindex(z.entry_id).fillna(True).to_numpy(bool)
        tmp=pd.DataFrame(dict(date=z.date,hour=hour,good=complete))
        g=tmp.groupby(['date','hour']).good
        five=g.transform('size').eq(5).to_numpy() & g.transform('all').to_numpy()
        obs=z.gate.eq('OBSERVED').to_numpy()
        for family,spec in fr['policies'][mode].items():
            base=0 if family=='free' else 1
            allowed=[i for i,(method,exit_rule) in enumerate(cat) if family=='free' or
                     (i>0 and (family!='fallback' or method=='market' or method.endswith('cross')))]
            for name in ('chosen','active_probe'):
                role=family+'_'+name;rule=spec[name];act=z[role].to_numpy();cash=z[role+'_always_cash'].iloc[0]
                check('choice_unavailable',act[~obs]==-1)
                if isinstance(rule,str):
                    expected=base if rule=='default' else spec['static_arm']
                    check('frozen_static',act[obs]==expected)
                else:
                    flow,kind,buffer=rule;col=kind+'_value_r'
                    tb=fm[fm.flow==flow].pivot(index='origin_id',columns='arm',values=col).loc[z.loc[obs,'origin_id']]
                    tb.insert(0,0,0.);matrix=tb[allowed].to_numpy();best=matrix.argmax(axis=1)
                    expected=np.where(matrix[np.arange(len(matrix)),best]>tb[base].to_numpy()+buffer,np.asarray(allowed)[best],base)
                    check('frozen_dynamic',act[obs]==expected)
                arm=act>0; ix=np.flatnonzero(arm)
                paid=np.zeros(len(z),bool); pnl=np.zeros(len(z));pnl[z.gate.eq('UNOBSERVED')]=0. if cash else np.nan
                sums=Counter();agg=[];mark=[];market_misses=[];selected_fills=[];paired=0
                for i in ix:
                    row=z.iloc[i];method,exit_rule=cat[act[i]]
                    q=raw.loc[(row.entry_id,method)];m=raw.loc[(row.entry_id,'market')]
                    suf=exit_rule+'_';p=q[suf+'net'];benchmark=m[suf+'net'];pnl[i]=p
                    if q.status==1 and np.isfinite(p):
                        paid[i]=True;mae=q[suf+'mae'];dd=q[suf+'giveback'];risk=row.risk
                        sums['strict']+=int(p>=.5*risk-1e-8 and mae<=.75*risk+1e-8 and dd<=risk+1e-8)
                        sums['favorable']+=int(p>1e-8 and mae<=1.5*risk+1e-8 and dd<=2*risk+1e-8)
                    if m.status!=1 or not np.isfinite(p) or not np.isfinite(benchmark):continue
                    paired+=1;sums['paired_delta']+=p-benchmark
                    agg.append((row.date,row.side,float(benchmark),int(paid[i])))
                    if not paid[i]:
                        market_misses.append(benchmark)
                        continue
                    selected_fills.append(benchmark)
                    improve=row.side*(m.fill_px-q.fill_px);hs=m[suf+'halfspread']-q[suf+'halfspread']
                    sums['entry_price_saving']+=improve;sums['own_halfspread_saving']+=hs
                    sums['timing_component']+=improve-hs;sums['exit_remainder']+=p-benchmark-improve
                    if np.isfinite(q[suf+'post10']) and np.isfinite(m[suf+'post10']):
                        mark.append((q[suf+'post10'],m[suf+'post10']))
                rr=ref.loc[(mode,role)];ct=[mode,role];ee=economics.loc[(mode,role)]
                check('frozen_policy_economics',np.isclose([len(z),z.eligible.sum(),obs.sum(),len(ix),int((obs&(act==0)).sum()),
                     paid.sum(),np.isnan(pnl).sum(),np.nansum(pnl),sums['strict'],sums['favorable']],
                     [rr.scheduled,rr.eligible,rr.observed,rr.armed,rr.waiting_at_gate,rr.closed,rr.unknown,rr.net_known,rr.strict,rr.favorable],rtol=0,atol=1e-7),ct)
                omitted=np.asarray(market_misses)
                expected=0. if not agg else sum(float(a.market.mean())*a.paid.sum() for _,a in
                     pd.DataFrame(agg,columns=['date','side','market','paid']).groupby(['date','side']))
                metrics=['paired_delta','entry_price_saving','own_halfspread_saving','timing_component','exit_remainder']
                check('execution_common_support_decomposition',np.isclose(
                      [paired,len(selected_fills),len(market_misses),sum(selected_fills),-omitted[omitted<0].sum(),
                       omitted[omitted>0].sum(),expected,*[sums[k] for k in metrics]],
                      [ee.paired_known,ee.paired_fills,ee.no_fill,ee.market_net_on_actual_fills,ee.avoided_negative_market,
                       ee.missed_positive_market,ee.market_same_count_random_expected,*[ee[k] for k in metrics]],atol=1e-7,rtol=0),ct)
                av=np.asarray(mark).mean(axis=0) if mark else np.full(2,np.nan)
                check('paired_markout_average',np.isclose([len(mark),av[0],av[1],av[0]-av[1]],
                    [ee.common_markout_n,ee.signed_10s_passive,ee.signed_10s_same_signal_market,ee.signed_10s_fill_difference],
                    equal_nan=True,rtol=0,atol=1e-8),ct)
                for scope,mask in [('five_resolved_slots',five),('continuous_native_hour_and_five_resolved_slots',five&continuous)]:
                    hf=hr.loc[(mode,role,scope)];sample=tmp[mask]
                    check('hour_filtered_economics',np.isclose([len(sample.drop_duplicates(['date','hour'])),sample.date.nunique(),
                          mask.sum(),z.eligible[mask].sum(),obs[mask].sum(),arm[mask].sum(),np.nansum(pnl[mask])],
                          [hf.utc_hours,hf.dates,hf.starts,hf.eligible,hf.observed,hf.submitted,hf.net],atol=1e-7,rtol=0),ct)
                events.append(dict(mode=mode,role=role,starts=len(z),armed=len(ix),closed=int(paid.sum()),
                              unknown=int(np.isnan(pnl).sum()),net=float(np.nansum(pnl))))
    result=dict(**check.record(),dates=len(dates),source_actions_sha=seal['selected'],accounts=events)
    out.mkdir(exist_ok=True,parents=True);(out/'passive_policy_economics_audit.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('study','raw','policy','out'):p.add_argument(n,type=Path)
    p.add_argument('--dates',nargs='+',default=['2025-10-01','2025-11-03'])
    p.add_argument('--evaluation',action='store_true')
    args=p.parse_args()
    r=evaluation(args.raw,args.policy,args.out) if args.evaluation else native(args.study,args.raw,args.policy,args.dates,args.out)
    print(json.dumps(r,indent=2));raise SystemExit(r['status']!='PASS')
