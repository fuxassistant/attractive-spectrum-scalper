"""Frozen active decisions versus a development-only age/side/contact hazard, on the same slot schedule."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import account
from .learner import ROOT,digest,dump_json

OUT=ROOT/'posthoc_hazard_v1'
PROTOCOL=Path(__file__).with_name('hazard_control_protocol.json')
FIELDS=['event_id','episode_id','decision_minute','age_min','side','kind_code']
FEATURES=['constant','age_30','age_after_10','age_after_30','age_after_60','age_after_90',
    'side','continuing','return_inside','age_continuing','age_return','side_continuing','side_return']
DRAWS=8192
L2=8.
MASK64=(1<<64)-1


def utc():
    return datetime.now(timezone.utc).isoformat()


def design(x):
    age=x.age_min.to_numpy(float)
    side=x.side.to_numpy(float)
    kind=x.kind_code.to_numpy(int)
    if not np.array_equal(age,x.decision_minute.to_numpy()-x.episode_id.to_numpy()):
        raise ValueError('Age is not observable elapsed time since the frozen origin')
    if not np.isin(kind,[0,1,2]).all() or not np.isin(side,[-1.,1.]).all() or (age<0).any():
        raise ValueError('Invalid released action')
    a=age/30.
    c=kind==1
    r=kind==2
    return np.column_stack([np.ones(len(x)),a,*[np.maximum(0.,age-k)/30. for k in [10,30,60,90]],
        side,c,r,a*c,a*r,side*c,side*r])


def dev_risk_set(root,year):
    source=root/'events_dev_v1'/str(year)/'events.parquet'
    decisions=root/'learner_dev_v1'/'predictions'/f'entry_predictions_{year}.parquet'
    x=pd.read_parquet(source,columns=FIELDS)
    val=pd.read_parquet(decisions,columns=['event_id','episode_id','decision_minute','v_managed_cash','enter_active'])
    if not x[['event_id','episode_id','decision_minute']].equals(val[['event_id','episode_id','decision_minute']]):
        raise ValueError('Archived entry forecast identity differs from source X')
    ordered=val[val.enter_active].sort_values(['decision_minute','v_managed_cash','event_id'],ascending=[True,False,True])
    chosen=ordered.drop_duplicates('episode_id').set_index('episode_id')
    x['active_id']=x.episode_id.map(chosen.event_id)
    x['active_minute']=x.episode_id.map(chosen.decision_minute)
    risk=x[x.active_minute.isna()|x.decision_minute.le(x.active_minute)].copy()
    risk['picked']=risk.event_id.eq(risk.active_id)
    risk['year']=year
    if risk.picked.sum()!=len(chosen):raise ValueError('First active admissions changed')
    all_ep=pd.read_parquet(root/'events_dev_v1'/str(year)/'episodes.parquet',columns=['episode_id']).episode_id
    return risk,dict(year=year,scheduled_slots=len(all_ep),candidate_rows=len(x),at_risk_rows=len(risk),admitted=len(chosen),
        events_sha=digest(source),decisions_sha=digest(decisions))


def fit(x):
    z=design(x)
    clock=x.groupby(['episode_id','decision_minute'],sort=False).ngroup().to_numpy()
    selected=x.picked.to_numpy(float)
    nclock=clock.max()+1
    if np.bincount(clock,weights=selected).max()>1:raise ValueError('Multiple selected walls per clock')
    def objective(w):
        eta=z@w
        # Each clock has a WAIT alternative of logit zero.
        peak=np.zeros(nclock)
        np.maximum.at(peak,clock,eta)
        shifted=np.exp(eta-peak[clock])
        total=np.exp(-peak)+np.bincount(clock,weights=shifted,minlength=nclock)
        p=shifted/total[clock]
        loss=np.sum(np.log(total)+peak)-selected@eta+L2*.5*(w[1:]@w[1:])
        grad=z.T@(p-selected)
        grad[1:]+=L2*w[1:]
        return loss,grad
    start=np.zeros(z.shape[1])
    start[0]=np.log((selected.sum()+.5)/(nclock-selected.sum()+.5))
    res=minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-12,'gtol':1e-6})
    if not res.success or not np.isfinite(res.x).all():raise RuntimeError(str(res.message))
    return res.x,int(res.nit),float(res.fun)


def probabilities(x,coef):
    clock=x.groupby(['episode_id','decision_minute'],sort=False).ngroup().to_numpy()
    eta=design(x)@coef
    peak=np.zeros(clock.max()+1)
    np.maximum.at(peak,clock,eta)
    ex=np.exp(eta-peak[clock])
    denom=np.exp(-peak)+np.bincount(clock,weights=ex,minlength=len(peak))
    return ex/denom[clock]


def stable_random(seeds,episode,minute):
    val=(int(episode)*0xBF58476D1CE4E5B9+int(minute)*0x94D049BB133111EB+0xA829BD003B7CAE2F)&MASK64
    with np.errstate(over='ignore'):
        x=np.asarray(seeds,dtype='uint64')*np.uint64(0x9E3779B97F4A7C15)+np.uint64(val)
        x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        x=x^(x>>np.uint64(31))
    return (x>>np.uint64(11)).astype('float64')/2**53


def sample_schedule(events,episodes,coef,seeds):
    x=events.sort_values(['episode_id','decision_minute','event_id']).reset_index(drop=True).copy()
    x['hazard']=probabilities(x,coef) if len(x) else np.zeros(0)
    ep=episodes.sort_values('episode_id').reset_index(drop=True).copy()
    if ep.episode_id.duplicated().any() or x.event_id.duplicated().any():
        raise ValueError('Repeated slot/event')
    slot=ep.set_index('episode_id').index.get_indexer(x.episode_id)
    if (slot<0).any():raise ValueError('Released event outside the capital schedule')
    x['slot']=slot
    x['first_choice_probability']=0.
    roster=np.full((len(seeds),len(ep)),-1,np.int32)
    survival=np.ones(len(ep))
    for (k,m),g in x.groupby(['slot','decision_minute'],sort=False):
        j=g.index.to_numpy()
        h=g.hazard.to_numpy()
        x.loc[j,'first_choice_probability']=survival[k]*h
        survival[k]*=1.-h.sum()
        live=np.flatnonzero(roster[:,k]<0)
        draw=stable_random(seeds[live],g.episode_id.iat[0],m)
        pick=h.cumsum().searchsorted(draw,side='right')
        take=pick<len(j)
        roster[live[take],k]=j[pick[take]]
    ep['wait_probability']=survival
    if not np.allclose(np.bincount(slot,weights=x.first_choice_probability,minlength=len(ep))+survival,1.,atol=1e-11):
        raise ValueError('First-event and WAIT mass do not add to one')
    return x,ep,roster


def train_hazard(root,out):
    if (out/'hazard_seal.json').exists():
        lock=json.loads((out/'hazard_seal.json').read_text())
        if lock['protocol_sha']!=digest(PROTOCOL):raise ValueError('Registered hazard protocol changed')
        return lock
    out.mkdir(parents=True,exist_ok=True)
    frames=[]; inputs=[]
    for y in (2024,2025):
        frame,rec=dev_risk_set(root,y)
        frames.append(frame)
        inputs.append(rec)
    d=pd.concat(frames,ignore_index=True)
    coef,steps,objective=fit(d)
    d['hazard']=probabilities(d,coef)
    d['age_band']=pd.cut(d.age_min,[-1,10,30,60,90,120])
    d.groupby(['year','age_band','side','kind_code'],observed=True).agg(observed=('picked','sum'),
        at_risk=('picked','size'),expected=('hazard','sum')).to_csv(out/'development_calibration.csv')
    # Independent temporal diagnostic of the frequency model; it cannot change its parameters.
    early,_,_=fit(d[d.year.eq(2024)])
    late=d[d.year.eq(2025)].copy()
    late['earlier_probability']=probabilities(late,early)
    transfer=dict(observed=int(late.picked.sum()),expected_from_2024=late.earlier_probability.sum(),rows=len(late))
    lock=dict(timestamp=utc(),artifact='POSTHOC_HAZARD_PARAMETERS_BEFORE_TEST_FREQUENCIES_AND_OUTCOMES',
        protocol_sha=digest(PROTOCOL),source_sha=digest(Path(__file__)),features=FEATURES,coefficients=coef.tolist(),
        dev_input_hashes=inputs,optimizer_steps=steps,objective=objective,l2=L2,draws=DRAWS,transfer=transfer)
    dump_json(out/'hazard_seal.json',lock)
    return lock


def project_rosters(root,out,label,lock):
    source=root/f'events_{label}_v1'/'2026'
    folder=out/label
    folder.mkdir(exist_ok=True)
    design_files=[source/'episodes.parquet',source/'events.parquet']
    ep=pd.read_parquet(design_files[0],columns=['episode_id'])
    ev=pd.read_parquet(design_files[1],columns=FIELDS)
    seeds=np.arange(DRAWS,dtype='uint64')
    x,ep,roster=sample_schedule(ev,ep,np.array(lock['coefficients']),seeds)
    short,_,earlier=sample_schedule(ev[ev.age_min.le(60)],ep[['episode_id']],np.array(lock['coefficients']),seeds[:17])
    padded_age=np.r_[x.age_min.to_numpy(),np.inf]
    padded_id=np.r_[x.event_id.to_numpy(dtype='int64'),-1]
    before=np.where(padded_age[roster[:17]]<=60,padded_id[roster[:17]],-1)
    short_ids=np.r_[short.event_id.to_numpy(dtype='int64'),-1][earlier]
    if not np.array_equal(before,short_ids):
        raise ValueError('Deleting future contacts changed an earlier random decision')
    x.to_parquet(folder/'event_catalog.parquet',index=False)
    ep.to_parquet(folder/'schedule.parquet',index=False)
    np.savez_compressed(folder/'first_orders.npz',orders=roster,seeds=seeds)
    seal=dict(at=utc(),fit_sha=digest(out/'hazard_seal.json'),calendar_hash=digest(design_files[0]),x_hash=digest(design_files[1]),
        event_catalog=digest(folder/'event_catalog.parquet'),schedule=digest(folder/'schedule.parquet'),orders=digest(folder/'first_orders.npz'),
        prefix_replay_seeds=17,prefix_cut_min=60,prefix_mismatches=0,
        order_encoding='column is original slot row; value is zero-based event_catalog row, or -1 WAIT')
    dump_json(folder/'entry_seal.json',seal)
    return x,ep,roster


def input_payoffs(root,label,x,ep):
    run=root/f'{label}_run_v1'
    opened=json.loads((run/'scored.json').read_text())
    out_path=run/'score'/'event_outcomes.parquet'
    if opened['event_outcomes']!=digest(out_path):
        raise ValueError('Outer outcome array changed after original score')
    orders=pd.read_parquet(run/'entry_orders.parquet',columns=['episode_id','active']).set_index('episode_id').reindex(ep.episode_id)
    if orders.active.isna().any():raise ValueError('A lot was removed from the original scored schedule')
    positions=pd.Series(np.arange(len(x)),index=x.event_id)
    ids=orders.active.map(positions)
    if (ids.isna()&orders.active.ne(-1)).any():raise ValueError('Actual active admitted an unknown event')
    actual=ids.fillna(-1).to_numpy('int32')
    d=pd.read_parquet(run/'stop_values.parquet',columns=['event_id','gate_status','stop_action']).set_index('event_id').reindex(x.event_id)
    if d.stop_action.isna().any() or (d.stop_action.ne(0)&d.gate_status.ne(1)).any():raise ValueError('Invalid frozen stop')
    y=pd.read_parquet(out_path,columns=['event_id','arm','net','status','filled']).set_index(['event_id','arm'])
    if y.index.duplicated().any():raise ValueError('Repeated candidate/arm')
    result={}
    for mode,arms in [('hard',np.zeros(len(x),int)),('managed',d.stop_action.to_numpy(int))]:
        arr=y.reindex(pd.MultiIndex.from_arrays([x.event_id,arms],names=['event_id','arm']))
        if not arr.status.isin([1,2]).all() or not np.array_equal(arr.net.isna(),arr.status.eq(2)):
            raise ValueError('Unreported or fabricated absolute payoff')
        result[mode]=dict(net=np.r_[arr.net.to_numpy(float),0.],filled=np.r_[arr.filled.to_numpy(bool),False],
            arm=np.r_[arms,0],gate=np.r_[d.gate_status.eq(1).to_numpy(),False])
    # Positive verification against the independently scored active books, including missing outcomes.
    book=pd.read_parquet(run/'score'/'ledger.parquet',columns=['role','episode_id','event_id','arm','net'])
    for mode,role in [('hard','active_same_entry_hard'),('managed','active_player')]:
        b=book[book.role.eq(role)].set_index('episode_id').reindex(ep.episode_id)
        if not np.array_equal(b.event_id,orders.active) or not np.allclose(b.net,result[mode]['net'][actual],equal_nan=True):
            raise ValueError('Original single-account selection/cash failed replay')
        if not np.array_equal(b.arm,result[mode]['arm'][actual]):
            raise ValueError('Different active stop arm')
    return actual,result


def descriptive(p):
    if not len(p):return dict(q025=np.nan,q50=np.nan,q975=np.nan,expected=np.nan)
    return dict(q025=np.quantile(p,.025),q50=np.quantile(p,.5),q975=np.quantile(p,.975),expected=p.mean())


def shape_balance(x,ep,ids,m,cohort):
    # The expected control counts and minutes have analytic probabilities at each sampled decision.
    data=x[x.slot.isin(np.flatnonzero(m))]
    selected=ids[m]
    actual=x.iloc[selected[selected>=0]]
    out=[dict(cohort=cohort,feature='orders',band='all',actual=len(actual),expected=data.first_choice_probability.sum()),
         dict(cohort=cohort,feature='mean_age_given_entry',band='all',actual=actual.age_min.mean(),
              expected=np.average(data.age_min,weights=data.first_choice_probability) if len(data) else np.nan)]
    for name,g in [('kind_code',data.kind_code),('side',data.side),('age_band',pd.cut(data.age_min,[-1,10,30,60,90,120]).astype(str))]:
        val=pd.cut(actual.age_min,[-1,10,30,60,90,120]).astype(str) if name=='age_band' else actual[name]
        for key,v in data.groupby(g,observed=True):
            out.append(dict(cohort=cohort,feature=name,band=str(key),actual=int((val==key).sum()),expected=v.first_choice_probability.sum()))
    return out


def analytic_slot(x,ep,active,lookup):
    # Sum against the entire causal distribution, including the no-order atom at each slot.
    event=np.r_[np.arange(len(x)),np.full(len(ep),-1)]
    slot=np.r_[x.slot,np.arange(len(ep))]
    probability=np.r_[x.first_choice_probability,ep.wait_probability]
    real=lookup['net'][active[slot]]
    null=lookup['net'][event]
    pair=np.isfinite(real)&np.isfinite(null)
    identity=active[slot]==event
    def expectation(values):
        return np.bincount(slot,weights=probability*values,minlength=len(ep))
    return pd.DataFrame(dict(episode_id=ep.episode_id,actual=np.where(np.isfinite(lookup['net'][active]),lookup['net'][active],np.nan),
        expected_known_control=expectation(np.nan_to_num(null)),control_unknown_probability=expectation(~np.isfinite(null)),
        identified_active_minus_control=expectation(np.where(pair,real-null,0.)),
        unidentified_probability=expectation(~pair&~identity)))


def simulate_scores(x,ep,orders,active,lookup,cohorts,mode):
    series=[]; summaries=[]; balance=[]; weekly=[]
    analytic=analytic_slot(x,ep,active,lookup)
    dates=pd.to_datetime(ep.episode_id,unit='m',utc=True).dt.strftime('%Y-%m-%d')
    for cohort,days in cohorts.items():
        m=dates.isin(days).to_numpy()
        ids=orders[:,m]
        a=active[m]
        real=lookup['net'][a]
        cash=lookup['net'][ids]
        pair=np.isfinite(real)[None,:]&np.isfinite(cash)
        identical=ids==a[None,:]
        unknown=~np.isfinite(cash)
        diff=np.sum(np.where(pair,real[None,:]-cash,0.),axis=1)
        unresolved=np.sum(~pair&~identical,axis=1)
        total=np.nansum(cash,axis=1)
        n=(ids>=0).sum(1)
        active_n=int(np.count_nonzero(a>=0))
        risk=pd.DataFrame(dict(seed=np.arange(len(orders)),cohort=cohort,mode=mode,submitted=n,
            filled=lookup['filled'][ids].sum(1),reached_gate=lookup['gate'][ids].sum(1),
            active_protection=(lookup['arm'][ids]!=0).sum(1),unpriced=unknown.sum(1),known_cash=total,
            paired_identified_active_minus_control=diff,paired_unidentified=unresolved))
        series.append(risk)
        for condition,g in [('unconditional',risk),('equal_submitted',risk[risk.submitted.eq(active_n)])]:
            allid=g[g.paired_unidentified.eq(0)]
            dd=g.paired_identified_active_minus_control.to_numpy()
            ac=float(np.nansum(real))
            stats=dict(cohort=cohort,mode=mode,condition=condition,seeds=len(g),planned_seeds=len(risk),sparse_exact=condition=='equal_submitted' and len(g)<50,
                slots=len(a),calendar_days=len(set(dates[m])),active_orders=active_n,active_fills=int(lookup['filled'][a].sum()),
                active_known_cash=ac,active_unpriced=int(np.count_nonzero(~np.isfinite(real))),full_identification_seeds=len(allid),
                fully_identified_fraction_control_at_least_active=float(np.mean(allid.paired_identified_active_minus_control.le(1e-8))) if len(allid) else np.nan,
                known_pairs_control_at_least_active=float((1+np.count_nonzero(dd<=1e-8))/(len(dd)+1)) if len(dd) else np.nan)
            for c in ['submitted','known_cash','paired_identified_active_minus_control','unpriced','paired_unidentified']:
                stats.update({c+'_'+k:v for k,v in descriptive(g[c].to_numpy()).items()})
            summaries.append(stats)
        if mode=='hard':balance.extend(shape_balance(x,ep,active,m,cohort))
        z=analytic.loc[m].copy()
        daily=z.groupby(dates[m].to_numpy()).sum(numeric_only=True)
        ci=account.date_interval(daily.identified_active_minus_control)
        weekly.append(dict(cohort=cohort,mode=mode,slots=len(a),days=len(daily),
            weeks=len(pd.to_datetime(daily.index).to_period('W-SUN').unique()),expected_control_known_cash=daily.expected_known_control.sum(),
            expected_unknown_slots=daily.control_unknown_probability.sum(),identified_active_minus_expected_control=daily.identified_active_minus_control.sum(),
            unidentified_expected_slots=daily.unidentified_probability.sum(),paired_week_low=ci[0],paired_week_high=ci[1]))
    return pd.concat(series,ignore_index=True),summaries,balance,weekly


def run(root=ROOT,out=OUT):
    lock=train_hazard(root,out)
    coef=lock['coefficients']
    if len(coef)!=len(FEATURES):raise ValueError('Mismatched hazard feature contract')
    # Lock both random order arrays before consulting either outer cash ledger or selected activity count.
    projection={label:project_rosters(root,out,label,lock) for label in ['test','late']}
    records=[]; summaries=[]; balances=[]; weeks=[]
    for label,(x,ep,orders) in projection.items():
        actual,y=input_payoffs(root,label,x,ep)
        cohorts=(account.cohort_dates() if label=='test' else
            {'late':set(pd.to_datetime(ep.episode_id,unit='m',utc=True).dt.strftime('%Y-%m-%d'))})
        if label=='test' and len(ep)!=10*len(cohorts['extended']):raise ValueError('Original full test schedule incomplete')
        for mode in ['hard','managed']:
            seed,summary,balance,weekly=simulate_scores(x,ep,orders,actual,y[mode],cohorts,mode)
            records.append(seed); summaries.extend(summary); balances.extend(balance); weeks.extend(weekly)
    seeds=pd.concat(records,ignore_index=True)
    seeds.to_parquet(out/'seed_results.parquet',index=False)
    pd.DataFrame(summaries).to_csv(out/'comparison.csv',index=False)
    pd.DataFrame(balances).to_csv(out/'age_side_contact_balance.csv',index=False)
    pd.DataFrame(weeks).to_csv(out/'week_uncertainty.csv',index=False)
    dump_json(out/'receipt.json',dict(status='COMPLETE',completed_at=utc(),fit_sha=digest(out/'hazard_seal.json'),
        seals={k:digest(out/k/'entry_seal.json') for k in projection},
        files={k:digest(out/k) for k in ['seed_results.parquet','comparison.csv','age_side_contact_balance.csv','week_uncertainty.csv']},
        scope='Descriptive post-hoc control for frozen active diagnostic, original primary/extended calendar plus separate later feed. No change to the primary strategy.',
        counts='Exact refers to submitted count; price absence is never a sampling criterion. Seeds with incompletely identified active-minus-control are retained and separately tallied.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path,default=OUT)
    a=p.parse_args()
    with threadpool_limits(limits=2):
        run(a.root,a.output)
