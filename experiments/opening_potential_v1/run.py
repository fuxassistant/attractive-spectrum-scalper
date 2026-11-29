"""Frozen ablations, delayed local correction, and equal-clock action replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.mechanical_lab.data import ROOT,digest
from experiments.loser_walkforward_v2.prepare import dump,check
from experiments.zone_conditional_v1.model import paired_day_interval
from .model import Transform,fit_path,fit_mean,fit_categorical,predict_path,predict_mean,row_scores
from .prepare import previous_weekday

NS=1_000_000_000
ACTIONS=('continuation_1r','continuation_2r','counter_1r','counter_2r')


def feature_groups(f):
    # Current address relation and availability also belong to the baseline.
    # Otherwise a new geometry coordinate could masquerade as historical memory.
    base=[c for c in f if c.startswith(('x_geo_','x_activity_','x_path_','x_context_','x_clock_'))]
    base += [c for c in f if c.startswith('x_place_profile_') and
             any(x in c for x in ('origin_offset','quote_known','coverage','observed_s','missing_s')) or
             (c.startswith('x_place_profile_') and c.endswith('_days'))]
    profile=base+[c for c in f if c.startswith('x_place_profile_') and c not in base]
    sequence=profile+[c for c in f if c.startswith('x_place_order_')]
    return dict(geometry=base,profile=profile,sequence=sequence,
                mbo=sequence+[c for c in f if c.startswith('x_mbo_')])


def adapt_means(f,pred,cfg):
    """Previous/current-day residual means; one issued origin per episode.

    No outcome of a source training row enters recent memory. Updates are
    evaluated before each new origin. This is a bounded residual adapter,
    not a fitted global retraining or a new policy optimizer.
    """
    output={kind:pred['sequence__q_'+kind].copy() for kind in ('clean','economic')}
    static={kind:pred['sequence__q_'+kind].copy() for kind in ('clean','economic')}
    receipts=[]
    metadata=f.drop_duplicates('date').set_index('date')[['symbol','excluded_main']]
    first=f.drop_duplicates(['episode_id','action_id'],keep='first')
    for action in ACTIONS:
        for phase in ('DRIVE','COUNTER'):
            group=f.loc[f.action_id.eq(action)&f.phase.eq(phase)]
            history=first.loc[first.action_id.eq(action)&first.phase.eq(phase)&~first.excluded_main&first.split.ne('train')]
            val=history.loc[history.split.eq('validation')]
            for i,r in group.iterrows():
                if r.split=='train' or r.excluded_main:
                    continue
                previous=previous_weekday(r.date)
                compatible=(previous in metadata.index and not metadata.loc[previous,'excluded_main']
                            and metadata.loc[previous,'symbol']==r.symbol)
                allowed=[r.date]+([previous] if compatible else [])
                for kind in ('clean','economic'):
                    release='release_ns' if kind=='clean' else 'economic_release_ns'
                    target=kind+'_reward_R'
                    valid=history.loc[history.date.isin(allowed)&history.symbol.eq(r.symbol)&
                        history.episode_id.ne(r.episode_id)&history[release].gt(0)&
                        history[release].lt(int(r.t_ns))&np.isfinite(history[target])]
                    if kind=='clean':
                        valid=valid.loc[valid.full_horizon_known]
                    n=len(valid); delta=0.
                    if n>=cfg['minimum_episodes']:
                        residual=valid[target].to_numpy()-pred['sequence__q_'+kind][valid.index]
                        delta=float(residual.sum()/(n+cfg['prior_episodes']))
                        output[kind][i]+=delta
                    static_delta=0.; static_count=0
                    if r.split=='test':
                        sv=val.loc[val[release].gt(0)&val[release].lt(int(r.t_ns))&np.isfinite(val[target])]
                        if kind=='clean':sv=sv.loc[sv.full_horizon_known]
                        static_count=len(sv)
                        if static_count>=cfg['minimum_episodes']:
                            static_delta=float((sv[target].to_numpy()-pred['sequence__q_'+kind][sv.index]).sum() /
                                (static_count+cfg['prior_episodes']))
                            static[kind][i]+=static_delta
                    receipts.append(dict(row_index=int(i),origin_id=r.origin_id,action_id=action,kind=kind,
                        t_ns=int(r.t_ns),date=r.date,count=n,changed=n>=cfg['minimum_episodes'],delta=delta,
                        max_feedback_ns=int(valid[release].max()) if n else -1,
                        static_count=static_count,static_delta=static_delta,
                        membership_sha256=hashlib.sha256(','.join(map(str,valid.index)).encode()).hexdigest()))
    for variant,values in (('sequence_recent2',output),('sequence_static_cal',static)):
        for kind in ('clean','economic'):pred[variant+'__q_'+kind]=values[kind]
        pred[variant+'__path']=pred['sequence__path'].copy()
        pred[variant+'__retention']=pred['sequence__retention'].copy()
    return pd.DataFrame(receipts)


def fixed_slots(f,spacing_seconds=331):
    selected=[]
    origins=f.drop_duplicates('origin_id')
    for day,g in origins.loc[~origins.excluded_main].groupby('date'):
        next_ns=-1
        for r in g.sort_values('t_ns').itertuples():
            if r.t_ns>=next_ns:
                selected.append(r.origin_id)
                next_ns=int(r.t_ns)+spacing_seconds*NS
    return selected


def _choice_for_physical(group,physical,take):
    candidates=group.loc[group.physical_side.eq(physical)&group.take_R.eq(take)]
    assert len(candidates)==1
    return int(candidates.index[0])


def policy_replay(f,pred,cfg):
    slots=set(fixed_slots(f,cfg['decision_spacing_seconds']))
    population=f.loc[f.origin_id.isin(slots)&f.split.isin(['validation','test'])]
    traces=[]
    variants=sorted({key.split('__')[0] for key in pred})
    for variant in variants:
        blocked=set()
        for oid,g in population.groupby('origin_id',sort=False):
            r=g.iloc[0]; day=r.date
            if day in blocked:continue
            scores=pred[variant+'__q_economic'][g.index]
            best=int(g.index[np.argmax(scores)])
            selected=bool(np.max(scores)>cfg['minimum_predicted_economic_R'])
            choices={'model':best if selected else None,'WAIT':None}
            if selected:
                take=int(f.take_R.iloc[best])
                choices.update(always_LONG=_choice_for_physical(g,1,take),
                    always_SHORT=_choice_for_physical(g,-1,take),
                    with_leg=_choice_for_physical(g,int(r.side),take),
                    against_leg=_choice_for_physical(g,-int(r.side),take),
                    random_side=_choice_for_physical(g,1 if int(hashlib.sha256(oid.encode()).hexdigest()[:8],16)%2 else -1,take))
            for control,index in choices.items():
                a=f.loc[index] if index is not None else None
                status=str(a.economic_status) if a is not None else 'WAIT'
                traces.append(dict(variant=variant,control=control,origin_id=oid,date=day,split=r.split,
                    t_ns=int(r.t_ns),action_id=str(a.action_id) if a is not None else 'WAIT',
                    predicted_economic_R=float(pred[variant+'__q_economic'][index]) if a is not None else 0.,
                    selected=a is not None,economic_status=status,
                    economic_reward_R=float(a.economic_reward_R) if a is not None else 0.,
                    economic_reward_usd_oz=float(a.economic_reward_usd_oz) if a is not None else 0.,
                    clean_reward_R=float(a.clean_reward_R) if a is not None else 0.,
                    clean_reward_usd_oz=float(a.clean_reward_usd_oz) if a is not None else 0.,
                    economic_entry_ns=int(a.economic_entry_ns) if a is not None else -1,
                    economic_exit_ns=int(a.economic_exit_ns) if a is not None else -1,
                    risk_per_oz=float(r.risk_per_oz)))
            if selected and f.economic_status.iloc[best] not in ('COMPLETE','EMPTY'):
                blocked.add(day)
    # All-slot fixed action controls give the absolute entry/WAIT comparison.
    for name in ACTIONS+('always_LONG_1r','always_SHORT_1r','random_side_1r'):
        blocked=set()
        for oid,g in population.groupby('origin_id',sort=False):
            r=g.iloc[0]
            if r.date in blocked:continue
            if name in ACTIONS:index=int(g.index[g.action_id.eq(name)][0])
            else:
                physical=1 if name=='always_LONG_1r' else -1 if name=='always_SHORT_1r' else (1 if int(hashlib.sha256(oid.encode()).hexdigest()[:8],16)%2 else -1)
                index=_choice_for_physical(g,physical,1)
            a=f.loc[index]
            traces.append(dict(variant='fixed',control=name,origin_id=oid,date=r.date,split=r.split,t_ns=int(r.t_ns),
                action_id=a.action_id,predicted_economic_R=np.nan,selected=True,economic_status=a.economic_status,
                economic_reward_R=float(a.economic_reward_R),economic_reward_usd_oz=float(a.economic_reward_usd_oz),
                clean_reward_R=float(a.clean_reward_R),clean_reward_usd_oz=float(a.clean_reward_usd_oz),
                economic_entry_ns=int(a.economic_entry_ns),economic_exit_ns=int(a.economic_exit_ns),risk_per_oz=float(r.risk_per_oz)))
            if a.economic_status not in ('COMPLETE','EMPTY'):blocked.add(r.date)
    trace=pd.DataFrame(traces)
    metrics=[]
    for (variant,control,split),g in trace.groupby(['variant','control','split']):
        trades=g.loc[g.selected]; unresolved=~trades.economic_status.isin(['COMPLETE','EMPTY'])
        known=trades.loc[~unresolved]
        complete=not unresolved.any()
        path=known.economic_reward_usd_oz.cumsum().to_numpy()
        dd=float(np.max(np.maximum.accumulate(np.r_[0.,path])-np.r_[0.,path])) if len(path) else 0.
        metrics.append(dict(variant=variant,control=control,split=split,decision_rows=len(g),
            selected=len(trades),filled=int(trades.economic_status.eq('COMPLETE').sum()),
            unresolved=int(unresolved.sum()),complete_replay=complete,
            economic_total_usd_oz=float(known.economic_reward_usd_oz.sum()) if complete else None,
            economic_mean_R=float(known.economic_reward_R.mean()) if complete and len(known) else None,
            clean_total_usd_oz=float(trades.clean_reward_usd_oz.sum()) if trades.clean_reward_usd_oz.notna().all() else None,
            max_realized_drawdown_usd_oz=dd if complete else None,
            positive_days=int((known.groupby('date').economic_reward_usd_oz.sum()>0).sum()),
            days=int(g.date.nunique())))
    return trace,metrics


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();source=ROOT/args.input;out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((source/'config.json').read_text()); manifest=json.loads((source/'manifest.json').read_text())
    for name,sha in manifest['artifacts'].items():check(source/name,sha)
    f=pd.read_parquet(source/'observations.parquet').sort_values(['t_ns','action_id']).reset_index(drop=True)
    dates=sorted(f.date.unique()); train_cutoff=int(pd.Timestamp(dates[cfg['split']['initial_days']],tz='UTC').value)
    test_cutoff=int(pd.Timestamp(dates[cfg['split']['initial_days']+cfg['split']['validation_days']],tz='UTC').value)
    base_train=f.split.eq('train')&~f.excluded_main
    known=base_train&f.full_horizon_known&f.release_ns.lt(train_cutoff)
    economic=base_train&f.economic_status.isin(['COMPLETE','EMPTY'])&f.economic_release_ns.lt(train_cutoff)&f.economic_release_ns.gt(0)
    groups=feature_groups(f); pred={};models={};fits=[]
    for variant in ['frequency',*groups]:
        for kind,k in [('path',7),('retention',5)]:pred[variant+'__'+kind]=np.empty((len(f),k))
        for kind in ('clean','economic'):pred[variant+'__q_'+kind]=np.empty(len(f))
    dump(out/'protocol.json',dict(config=cfg,input=str(source),input_manifest_sha256=digest(source/'manifest.json'),
        train_cutoff_ns=train_cutoff,test_cutoff_ns=test_cutoff,
        max_training_clean_release_ns=int(f.loc[known,'release_ns'].max()),
        max_training_economic_release_ns=int(f.loc[economic,'economic_release_ns'].max()),
        groups=groups,primary_variant='sequence',
        loss='Per-action conditional-mean squared error; separate .5 jointNLL + .5 eventNLL + .25 first-time RPS; separate coherent five-state gain/return/retention NLL.',
        policy='Four action means versus WAIT=0; threshold .05R; fixed331s decision spacing, 1oz stake, unresolved selected position blocks rest of date.',
        limitations=cfg['scope'],source_protocol=json.loads((source/'protocol.json').read_text()),
        implementation={p.name:digest(p) for p in Path(__file__).parent.glob('*.py') if p.name in ('run.py','model.py')}))
    with threadpool_limits(limits=2):
        for action in ACTIONS:
            mask=f.action_id.eq(action); ix=np.flatnonzero(mask); train=known&mask; econ=economic&mask
            for label,column,k in [('path','clean_state_index',7),('retention','retention_state_index',5)]:
                count=np.bincount(f.loc[train,column].to_numpy(int),minlength=k)
                pred['frequency__'+label][ix]=(count+1/k)/(count.sum()+1)
            pred['frequency__q_clean'][ix]=float(f.loc[train,'clean_reward_R'].mean())
            pred['frequency__q_economic'][ix]=float(f.loc[econ,'economic_reward_R'].mean())
            for variant,columns in groups.items():
                started=time.perf_counter()
                transform=Transform().fit(f.loc[train],columns)
                x=transform.transform(f.loc[mask]); xt=transform.transform(f.loc[train]); xe=transform.transform(f.loc[econ])
                opts=dict(l2=cfg['model']['coefficient_l2'],max_iter=cfg['model']['max_iter'],intercept_l2=cfg['model']['intercept_l2'])
                path,pr=fit_path(xt,f.loc[train,'clean_state_index'].to_numpy(int),**opts)
                retention,rr=fit_categorical(xt,f.loc[train,'retention_state_index'].to_numpy(int),**opts)
                clean,cr=fit_mean(xt,f.loc[train,'clean_reward_R'].to_numpy(float),l2=opts['l2'])
                econ_theta,er=fit_mean(xe,f.loc[econ,'economic_reward_R'].to_numpy(float),l2=opts['l2'])
                pred[variant+'__path'][ix]=predict_path(x,path)
                pred[variant+'__retention'][ix]=predict_path(x,retention)
                pred[variant+'__q_clean'][ix]=predict_mean(x,clean)
                pred[variant+'__q_economic'][ix]=predict_mean(x,econ_theta)
                models.setdefault(variant,{})[action]=dict(transform=transform.receipt(),path_theta=path,
                    retention_theta=retention,mean_clean=clean,mean_economic=econ_theta)
                receipt=dict(variant=variant,action_id=action,path=pr,retention=rr,clean=cr,economic=er,seconds=time.perf_counter()-started)
                fits.append(receipt);print(json.dumps(dict(variant=variant,action=action,seconds=receipt['seconds'],path_converged=pr['converged'],retention_converged=rr['converged'])),flush=True)
    dump(out/'models.json',models);dump(out/'fits.json',fits)
    adaptation=adapt_means(f,pred,cfg['adaptation']);adaptation.to_parquet(out/'adaptation.parquet',index=False)
    np.savez_compressed(out/'predictions.npz',**pred);f.to_parquet(out/'observations.parquet',index=False)
    metrics=[];daily=[]
    for variant in cfg['variants']:
        for split in ('validation','test'):
            sample=f.split.eq(split)&~f.excluded_main
            for day,g in f.loc[sample].groupby('date'):
                ok=g.full_horizon_known; ind=g.index[ok]
                score={k:float(np.nanmean(v)) for k,v in row_scores(pred[variant+'__path'][ind],f.clean_state_index.iloc[ind].to_numpy(int)).items()}
                ry=f.retention_state_index.iloc[ind].to_numpy(int)
                score['retention_nll']=float(-np.log(np.maximum(pred[variant+'__retention'][ind,ry],1e-15)).mean())
                score['clean_q_mse']=float(((pred[variant+'__q_clean'][ind]-f.clean_reward_R.iloc[ind])**2).mean())
                ei=g.index[g.economic_status.isin(['COMPLETE','EMPTY'])]
                score['economic_q_mse']=float(((pred[variant+'__q_economic'][ei]-f.economic_reward_R.iloc[ei])**2).mean())
                daily.append(dict(variant=variant,split=split,date=day,origins=g.origin_id.nunique(),actions=len(g),known_actions=len(ind),**score))
            rows=[d for d in daily if d['variant']==variant and d['split']==split]
            metrics.append(dict(variant=variant,split=split,days=len(rows),
                origins=int(f.loc[sample,'origin_id'].nunique()),unknown_actions=int((sample&~f.full_horizon_known).sum()),
                **{k:float(np.mean([d[k] for d in rows])) for k in score}))
    daily=pd.DataFrame(daily);daily.to_parquet(out/'daily_metrics.parquet',index=False)
    contrasts=[]
    for left,right in [('profile','geometry'),('sequence','profile'),('sequence','geometry'),('mbo','sequence'),
        ('sequence_recent2','sequence'),('sequence_static_cal','sequence'),('sequence_recent2','sequence_static_cal')]:
        for metric in ('path_score','retention_nll','clean_q_mse','economic_q_mse','conditional_take_stop_nll'):
            a=daily.loc[daily.variant.eq(left)&daily.split.eq('test')].set_index('date')[metric]
            b=daily.loc[daily.variant.eq(right)&daily.split.eq('test')].set_index('date')[metric]
            contrasts.append(dict(left=left,right=right,metric=metric,**paired_day_interval((a-b).to_numpy())))
    trace,policy=policy_replay(f,pred,cfg['policy']);trace.to_parquet(out/'policy_trace.parquet',index=False)
    dump(out/'metrics.json',dict(prediction_metrics=metrics,policy_metrics=policy,contrasts=contrasts,
        rows=len(f),origins=f.origin_id.nunique(),dates=f.date.nunique(),
        target_counts=f.groupby(['action_id','clean_event']).size().to_dict(),
        admission='EXPLORATORY_FIXED_ACTION_MACHINE; no unseen-period or capital-growth admission'))
    dump(out/'manifest.json',dict(status='STUDY_COMPLETE_EXPLORATORY',
        artifacts={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'}))
    print(json.dumps(dict(status='STUDY_COMPLETE',origins=int(f.origin_id.nunique()),rows=len(f))),flush=True)


if __name__=='__main__':main()
