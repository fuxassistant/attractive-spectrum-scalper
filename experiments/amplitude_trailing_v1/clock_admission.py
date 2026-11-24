"""Walk-forward pre-entry amplitude admission from venue clocks and past range geometry."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


HERE = Path(__file__).resolve().parent
UTC, LONDON, NEW_YORK, CHINA = 'UTC','Europe/London','America/New_York','Asia/Shanghai'
# kind controls both external calendar interpretation and the predictive allowlist.
SLOTS = {
    'tokyo_open': ('Asia/Tokyo',540,'convention'), 'sge_open': (CHINA,540,'sge'),
    'sge_am': (CHINA,615,'sge'), 'sge_pm': (CHINA,855,'sge'),
    'sge_night': (CHINA,1200,'sge_night'), 'london_open': (LONDON,480,'convention'),
    'lbma_am': (LONDON,630,'lbma'), 'lbma_pm': (LONDON,900,'lbma_pm'),
    'fx_1600': (LONDON,960,'convention'), 'comex_0820': (NEW_YORK,500,'convention'),
    'us_0830': (NEW_YORK,510,'release_unknown'), 'us_cash': (NEW_YORK,570,'nyse'),
    'us_1000': (NEW_YORK,600,'release_unknown'), 'gc_settle': (NEW_YORK,809,'regular_settlement'),
    'fomc': (NEW_YORK,840,'fomc'), 'fomc_press': (NEW_YORK,870,'fomc')}
SGE_CLOSED = [('2025-10-01','2025-10-08'),('2026-01-01','2026-01-03'),('2026-02-15','2026-02-23')]
UK_CLOSED = ['2025-12-25','2025-12-26','2026-01-01']
US_CLOSED = ['2025-11-27','2025-12-25','2026-01-01','2026-01-19','2026-02-16']
MEETINGS = ['2025-10-29','2025-12-10','2026-01-28']
SHIFTS = [-60,-30,0,30,60]
FOLDS = ['2025-12','2026-01','2026-02']
STATE = ['width','spread','position_frac','iterations','center_crossings','center_shift_frac',
         'width_change_frac','outside_fraction','path_efficiency','low_edge_fraction','high_edge_fraction']
ORIGIN_COLS = ['origin_id','date','decision_ns','eligible','admission_reason',*STATE]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')


def scheduled(local_dates, kind):
    dates = pd.Series(local_dates.strftime('%Y-%m-%d'))
    days = np.asarray(local_dates.weekday < 5)
    if kind in ('sge','sge_night'):
        for low, high in SGE_CLOSED:
            days &= ~dates.between(low,high).to_numpy()
        if kind=='sge_night':
            days &= ~dates.isin(['2025-12-31','2026-02-13']).to_numpy()
    if kind in ('lbma','lbma_pm'):
        days &= ~dates.isin(UK_CLOSED).to_numpy()
        if kind=='lbma_pm':
            days &= ~dates.isin(['2025-12-24','2025-12-31']).to_numpy()
    if kind in ('nyse','regular_settlement'):
        days &= ~dates.isin(US_CLOSED).to_numpy()
        if kind=='regular_settlement':
            # Omit special-session windows unless the venue-specific fixing time is established.
            days &= ~dates.isin(['2025-11-28','2025-12-24','2025-12-31']).to_numpy()
    if kind=='fomc':
        days &= dates.isin(MEETINGS).to_numpy()
    return days


def clocks(frame, shift=0):
    ts = pd.DatetimeIndex(pd.to_datetime(frame.decision_ns,utc=True))
    if len(ts) and (ts.min()<pd.Timestamp('2025-10-01',tz=UTC) or ts.max()>=pd.Timestamp('2026-03-01',tz=UTC)):
        raise ValueError('Holiday and clock map is limited to the recorded development dates')
    zones = {z:ts.tz_convert(z) for z, _, _ in SLOTS.values()}
    features, detail = {}, {}
    london = zones[LONDON].tz_localize(None)
    ny = zones[NEW_YORK].tz_localize(None)
    mismatch = np.asarray((london-ny) != pd.Timedelta(hours=5))
    features['dst_mismatch'] = mismatch
    for name, (zone, minute, kind) in SLOTS.items():
        local = zones[zone]
        elapsed = np.asarray(local.hour*60+local.minute-minute-shift)
        before = (elapsed>=-15)&(elapsed<0)
        after = (elapsed>=0)&(elapsed<15)
        active = scheduled(local,kind)
        detail[name] = (before,after,active)
        if kind not in ('convention','release_unknown'):
            features[name+'_before'] = active & before
            features[name+'_after'] = active & after
    return pd.DataFrame(features,index=frame.index),detail


def states(frame):
    def clamp(col,lo,hi):
        return np.clip(frame[col].fillna(0).to_numpy(dtype=float),lo,hi)
    width = np.log1p(clamp('width',0,200))
    position = clamp('position_frac',-1,2)
    direction = np.where(position<=.5,1.,-1.)
    return np.column_stack([width,width**2/4,clamp('spread',0,1)*4,direction,
        np.minimum(position,1-position),np.log1p(clamp('iterations',0,8)),
        np.log1p(clamp('center_crossings',0,24)),clamp('center_shift_frac',-3,3)*direction,
        clamp('width_change_frac',-2,3),clamp('outside_fraction',0,1),
        clamp('path_efficiency',0,1),clamp('low_edge_fraction',0,1)+clamp('high_edge_fraction',0,1)])


def matrices(frame,shift):
    minute = ((frame.decision_ns//60_000_000_000)%1440).to_numpy()
    s = states(frame)
    u = np.column_stack([f(2*np.pi*k*minute/1440) for k in range(1,5) for f in (np.sin,np.cos)])
    c = clocks(frame,shift)[0].to_numpy(dtype=float)
    def cross(a,b):
        return (a[:,:,None]*b[:,None,:]).reshape(len(a),-1)
    # Generic time-of-day by state is also in the baseline and additive specification.
    us = np.column_stack([s,u,cross(u,s)])
    return {'time':u, 'state':s, 'time_state':us, 'venue_only':np.column_stack([u,c]),
            'additive':np.column_stack([us,c]),'interaction':np.column_stack([us,c,cross(c,s)])}


def dates_before(root, month):
    return sorted(p.name for p in (root/'days').iterdir() if p.is_dir() and '2025-10-01'<=p.name<month+'-01')


def origins(root, dates):
    if not dates or min(dates)<'2025-10-01' or max(dates)>='2026-03-01':
        raise ValueError('Pre-March origin support required')
    f=pd.concat([pd.read_parquet(root/'days'/d/'origins.parquet',columns=ORIGIN_COLS) for d in dates],ignore_index=True)
    if f.origin_id.duplicated().any() or not f.decision_ns.is_monotonic_increasing or f.groupby('date').size().ne(101).any():
        raise ValueError('Incomplete or overlapping clock grid')
    return f


def read_labels(root,x):
    # No market or entry outcomes are used to select the frozen physical order key.
    labels=[]
    for day,part in x.groupby('date',sort=False):
        if day>='2026-03-01':
            raise ValueError('Pre-March only')
        active=part.loc[part.eligible,['origin_id','position_frac']].copy()
        if active.empty:
            continue
        path=root/'days'/day/'entries.parquet'
        contracts=pd.read_parquet(path,columns=['origin_id','entry_id','risk_unit','side','entry_mode'])
        eligible=active.merge(contracts.query('entry_mode=="return"'),on='origin_id',validate='one_to_many')
        wanted=np.where(eligible.position_frac<=.5,1,-1)
        chosen=eligible.loc[eligible.side==wanted,['origin_id','entry_id','risk_unit']]
        if len(chosen)!=len(active):
            raise ValueError('Exactly one static order required per eligible origin')
        result=pd.read_parquet(path.with_name('outcomes.parquet'),filters=[('policy_id','=',0)],
            columns=['entry_id','status','net','strict_ok','favorable_ok','hold_s','entry_offset_ns'])
        labels.append(chosen.merge(result,on='entry_id',validate='one_to_one'))
    if not labels:
        raise ValueError('No available training commitments')
    y=x[['origin_id','eligible','date']].merge(pd.concat(labels),on='origin_id',how='left',validate='one_to_one')
    if (y.eligible != y.status.notna()).any() or (y.hold_s.dropna()>540).any():
        raise ValueError('Order or horizon mismatch')
    y['outcome'] = y.net.where(y.status.eq(1),0.).mask(y.status.eq(2))
    return y


def predict(train, y, test, shifts=SHIFTS):
    ok=train.eligible & y.outcome.notna()
    if not np.array_equal(train.origin_id,y.origin_id) or train.date.max()>=test.date.min():
        raise ValueError('Forecast dates or labels are out of order')
    days=train.loc[ok,'date']
    weights=(1/days.groupby(days).transform('size')).to_numpy()
    weights*=len(weights)/weights.sum()
    output=test[['date','origin_id','decision_ns','eligible']].copy()
    output['send_wait']=False
    output['send_mechanical']=output.eligible
    names={}
    for shift in shifts:
        a,b=matrices(train.loc[ok],shift),matrices(test,shift)
        specs=list(a) if shift==0 else ['interaction']
        for spec in specs:
            role=spec if shift==0 else f'shift_{shift:+d}'
            reg=Ridge(alpha=32,solver='lsqr',tol=1e-8).fit(a[spec],y.loc[ok,'outcome'],sample_weight=weights)
            threshold=float(np.quantile(reg.predict(a[spec]),.8))
            pred=reg.predict(b[spec])
            output['pred_'+role]=pred
            output['send_'+role]=test.eligible & (pred>0.)
            output['rank_'+role]=test.eligible & (pred>threshold)
            names[role]=threshold
    return output,names


def phase_table(x,y,fold):
    c,det=clocks(x)
    stats=[]
    for name,(before,after,active) in det.items():
        kind=SLOTS[name][2]
        for phase,p in [('before',before),('after',after)]:
            for regime,mask in [('scheduled',p&active),('outside_calendar',p&~active)]:
                q=y.loc[mask]
                n=len(q)
                nonfills=q.status.isin([0,3]); complete=q.status.eq(1); unknown=q.status.eq(2)
                stats.append(dict(fold=fold,slot=name,kind=kind,phase=phase,calendar=regime,
                    dates=int(q.date.nunique()),grid=n,eligible=int(q.eligible.sum()),complete=int(complete.sum()),
                    nonfill=int(nonfills.sum()),unknown=int(unknown.sum()),mechanical_net=q.outcome.sum(),
                    strict=int(q.strict_ok.eq(True).sum()),favorable=int(q.favorable_ok.eq(True).sum()),
                    dst_mismatch_grid=int(c.dst_mismatch[mask].sum())))
    return stats


def day_accounts(x,y,decision):
    if not np.array_equal(x.origin_id,decision.origin_id) or not np.array_equal(y.origin_id,decision.origin_id):
        raise ValueError('Forecast key mismatch')
    decisions=[c for c in decision if c.startswith(('send_','rank_'))]
    q=pd.concat([decision[decisions].astype(float),x[['date','decision_ns','eligible','position_frac','width']],
                 y[['outcome','status','risk_unit','strict_ok','favorable_ok','entry_offset_ns']]],axis=1)
    q['utc_minute']=(q.decision_ns//60_000_000_000)%1440
    q['nearest_side']=np.where(q.position_frac<=.5,1,-1)
    # Fixed dollar width bands are also applied on the shift and controls without fitting to outcomes.
    q['width_bin']=np.searchsorted([1.,2.,4.,8.],q.width)
    q['canonical_support']=q.eligible & q.status.ne(2)
    for prefix in ['send_','rank_']:
        for name,group in [('exact_utc',['utc_minute']),('utc_hour_side_width',['utc_hour','nearest_side','width_bin'])]:
            q['utc_hour']=q.utc_minute//60
            match=prefix+'matched_'+name
            q[match]=0.
            used=q.loc[q.canonical_support]
            q.loc[used.index,match]=used.groupby(group)[prefix+'interaction'].transform('mean')
            decisions.append(match)
            if abs(q[match].sum()-used[prefix+'interaction'].sum())>1e-8:
                raise ValueError('Exact budget clock control mismatch')
    accounts=[]
    pairs=[]
    for day,g in q.groupby('date',sort=False):
        eligible=g.eligible.to_numpy()
        complete=g.status.eq(1).to_numpy()
        unknown=g.status.eq(2).to_numpy()
        net=g.outcome.to_numpy(dtype=float)
        risk=g.risk_unit.to_numpy(dtype=float)
        grid=len(g)
        for name in decisions:
            frac=g[name].to_numpy()
            acted=frac>0
            known=~(acted&unknown)
            matched='matched_' in name
            # A matched control deliberately uses only mechanically supported rows.
            if matched:
                known &= ~unknown
            pnl=np.where(acted,frac*net,0.)
            accounts.append(dict(date=day,role=name,grid=grid,eligible=int(sum(eligible)),
                idle=int(sum(eligible&~acted)),ineligible=int(sum(~eligible)),known_grid=int(sum(known)),
                sent_equiv=frac.sum(),sent_rows=int(sum(acted)),complete_equiv=frac[complete].sum(),
                nonfill_equiv=frac[g.status.isin([0,3])].sum(),unknown_equiv=frac[unknown].sum(),
                filled_unknown_equiv=frac[unknown & g.entry_offset_ns.ge(0).to_numpy()].sum(),
                strict_equiv=frac[g.strict_ok.eq(True).fillna(False).to_numpy(dtype=bool)].sum(),
                favorable_equiv=frac[g.favorable_ok.eq(True).fillna(False).to_numpy(dtype=bool)].sum(),
                observed_net=float(np.nansum(pnl)),known_net_per_grid=float(np.nansum(pnl)/sum(known)) if sum(known) else np.nan,
                stress_charge_one_R_per_grid=float((np.nansum(pnl)-np.nansum(frac[unknown]*risk[unknown]))/grid)))
        for prefix in ['send_','rank_']:
            ctrl=['send_wait','send_mechanical'] + [prefix+n for n in ['time','state','time_state','venue_only','additive',
               'shift_-60','shift_-30','shift_+30','shift_+60','matched_exact_utc','matched_utc_hour_side_width']]
            for name in ctrl:
                difference=g[prefix+'interaction'].to_numpy()-g[name].to_numpy()
                # Same action on a censored actual trade fixes the counterfactual difference at zero.
                # For matched controls selection is frozen conditional on mechanical support, mask all unknown.
                ok=(~unknown | (difference==0)) if 'matched_' not in name else ~unknown
                delta=np.where(difference==0,0.,difference*net)
                pairs.append(dict(date=day,policy=prefix+'interaction',control=name,
                    grid=grid,paired_known=int(sum(ok)),changed=int(np.count_nonzero(difference)),
                    net_delta=float(np.sum(delta[ok])),per_known=float(np.mean(delta[ok])),
                    stress_minus_R_per_grid=float((np.nansum(delta)-np.nansum(np.abs(difference[unknown])*risk[unknown]))/grid)))
    return accounts,pairs


def colliding(x,fold):
    actual=clocks(x,0)[0].drop(columns='dst_mismatch').any(axis=1)
    rec=[]
    for shift in SHIFTS:
        active=clocks(x,shift)[0].drop(columns='dst_mismatch').any(axis=1)
        rec.append(dict(fold=fold,shift=shift,shifted_active=int(active.sum()),actually_active=int(actual.sum()),
                        shifted_and_actual=int((active&actual).sum()),eligible_shifted=int((x.eligible&active).sum()),
                        eligible_shifted_and_actual=int((x.eligible&active&actual).sum())))
    return rec


def aggregate(accounts,pairs):
    a=pd.DataFrame(accounts)
    p=pd.DataFrame(pairs)
    for d in [a,p]:
        d['month']=d.date.str[:7]
    summed=['grid','eligible','idle','ineligible','known_grid','sent_equiv','sent_rows','complete_equiv',
            'nonfill_equiv','unknown_equiv','filled_unknown_equiv','strict_equiv','favorable_equiv','observed_net']
    summary=[]
    ci=[]
    for month in [*FOLDS,'all']:
        aa=a if month=='all' else a.loc[a.month.eq(month)]
        pp=p if month=='all' else p.loc[p.month.eq(month)]
        for role,g in aa.groupby('role'):
            d={k:float(g[k].sum()) for k in summed}
            d.update(month=month,role=role,dates=g.date.nunique(),mean_daily_net_per_known_grid=g.known_net_per_grid.mean(),
                     mean_daily_stress_minus_R_per_grid=g.stress_charge_one_R_per_grid.mean())
            summary.append(d)
        for (role,control),g in pp.groupby(['policy','control']):
            daily=g.set_index('date').sort_index()
            weeks=pd.DatetimeIndex(daily.index).to_period('W-SUN')
            byweek=daily.groupby(weeks).per_known.agg(['sum','count'])
            rng=np.random.default_rng(5921)
            boot=rng.integers(len(byweek),size=(5000,len(byweek)))
            reps=byweek['sum'].to_numpy()[boot].sum(1)/byweek['count'].to_numpy()[boot].sum(1)
            lo,hi=np.quantile(reps,[.025,.975])
            ci.append(dict(month=month,policy=role,control=control,dates=len(daily),weeks=len(byweek),
                grid=daily.grid.sum(),known_slots=daily.paired_known.sum(),changed=daily.changed.sum(),
                observed_total_difference=daily.net_delta.sum(),mean_daily_per_paired_known=daily.per_known.mean(),
                week_ci_low=lo,week_ci_high=hi,stress_minus_R_per_grid=daily.stress_minus_R_per_grid.mean()))
    return a,p,pd.DataFrame(summary),pd.DataFrame(ci)


def gate(summary,evidence):
    trials=summary.loc[(summary.role=='send_interaction')&(summary.month!='all')].set_index('month')
    e=evidence.loc[(evidence.policy=='send_interaction')&(evidence.month=='all')].set_index('control')
    additive=evidence.loc[(evidence.policy=='send_interaction')&(evidence.control=='send_additive')&(evidence.month!='all')]
    return {
        'positive_all_months':bool(trials.mean_daily_net_per_known_grid.gt(0).all()),
        'completed_at_least_30_all_months':bool(trials.complete_equiv.ge(30).all()),
        'additive_improvement_at_least_two_months':bool(additive.mean_daily_per_paired_known.gt(0).sum()>=2),
        'positive_pooled_vs_all_controls':bool(e.loc[['send_wait','send_time_state','send_additive','send_matched_exact_utc',
            'send_shift_-60','send_shift_-30','send_shift_+30','send_shift_+60'],'mean_daily_per_paired_known'].gt(0).all()),
        'pooled_lower_week_ci_positive_vs_wait_and_time_state':bool(e.loc[['send_wait','send_time_state'],'week_ci_low'].gt(0).all()),
    }


def run(root,out):
    cfg_path=HERE/'clock_admission_protocol.json'
    source_identity=sha(Path(__file__))
    cfg=json.loads(cfg_path.read_text())
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'contract.json',{'protocol':cfg,'protocol_sha256':sha(cfg_path),'source_sha256':source_identity,
              'upstream_protocol_sha256':sha(root/'protocol.json')})
    accounts=[]; pairs=[]; phases=[]; collisions=[]; coverage=[];day_audit=[]
    dates=dates_before(root,'2026-03')
    dst_train=origins(root,[d for d in dates if d<='2025-10-17'])
    dst_test=origins(root,[d for d in dates if '2025-10-20'<=d<='2025-11-07'])
    dst_pred,dst_cut=predict(dst_train,read_labels(root,dst_train),dst_test)
    dst_path=out/'decisions_dst_fall.parquet'
    dst_pred.to_parquet(dst_path,index=False)
    write_json(out/'sealed_dst_fall.json',dict(train_end=dst_train.date.max(),test_dates=sorted(dst_test.date.unique()),
              forecast_sha256=sha(dst_path),rank_score_cutoffs=dst_cut))
    dst_y=read_labels(root,dst_test)
    da,dp=day_accounts(dst_test,dst_y,dst_pred)
    for data,name in [(da,'dst_date_accounts'),(dp,'dst_paired_daily')]:
        raw=pd.DataFrame(data)
        raw['regime']=np.select([raw.date<'2025-10-27',raw.date<'2025-11-03'],['before','mismatch'],default='after')
        raw.to_csv(out/(name+'.csv'),index=False)
    for label,mask in [('fall_before',dst_test.date<'2025-10-27'),
                       ('fall_mismatch',dst_test.date.between('2025-10-27','2025-10-31')),
                       ('fall_after',dst_test.date>='2025-11-03')]:
        phases.extend(phase_table(dst_test.loc[mask],dst_y.loc[mask],label))
    for fold in FOLDS:
        train=origins(root,[d for d in dates if d[:7]<fold])
        test=origins(root,[d for d in dates if d[:7]==fold])
        ytrain=read_labels(root,train)
        pred,thresholds=predict(train,ytrain,test)
        p=out/('decisions_'+fold+'.parquet')
        pred.to_parquet(p,index=False)
        write_json(out/('sealed_'+fold+'.json'),dict(month=fold,train_start=train.date.min(),train_end=train.date.max(),
          train_eligible=int(train.eligible.sum()),train_unknown=int(ytrain.status.eq(2).sum()),
          test_dates=sorted(test.date.unique()),decisions_sha256=sha(p),rank_score_cutoffs=thresholds))
        actual=read_labels(root,test)
        acc,paired=day_accounts(test,actual,pd.read_parquet(p))
        accounts.extend(acc); pairs.extend(paired);phases.extend(phase_table(test,actual,fold));collisions.extend(colliding(test,fold))
        day_audit.extend(test.groupby(['date','admission_reason']).size().rename('rows').reset_index().to_dict('records'))
        coverage.append(dict(fold=fold,train_days=train.date.nunique(),test_days=test.date.nunique(),
                             tested_dst_mismatch_days=test.loc[clocks(test)[0].dst_mismatch,'date'].nunique(),
                             trained_dst_mismatch_days=train.loc[clocks(train)[0].dst_mismatch,'date'].nunique()))
    a,p,s,c=aggregate(accounts,pairs)
    checks=gate(s,c)
    for data,name in [(a,'date_accounts'),(p,'paired_daily'),(s,'economic_summary'),(c,'paired_week_intervals'),
        (pd.DataFrame(phases),'phase_census'),(pd.DataFrame(collisions),'phase_collisions'),
        (pd.DataFrame(coverage),'dst_coverage'),(pd.DataFrame(day_audit),'origin_admission_census')]:
        data.to_csv(out/(name+'.csv'),index=False)
    r=dict(status='PASS_DEVELOPMENT_GATES' if all(checks.values()) else 'STOP_BEFORE_MARCH',
        gate=checks,first_date=dates[0],last_date=dates[-1],dev_dates=len(dates),
        archived_first_trailing_evaluation_previously_explored=True,
        historical_market_scope='GC, nearest-edge reclaim, hard exit, no holdout market data opened by this study')
    r['sha256']={f.name:sha(f) for f in out.iterdir() if f.is_file()}
    write_json(out/'receipt.json',r)
    return r


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path); parser.add_argument('out',type=Path)
    args=parser.parse_args()
    print(run(args.study,args.out)['status'])
