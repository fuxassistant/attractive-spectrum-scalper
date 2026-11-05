"""Fixed chronological probes of representation, loss, and recent feedback."""
from __future__ import annotations
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.mechanical_lab.data import ROOT,digest
from experiments.loser_walkforward_v2.prepare import dump,check
from .loss import STATES,EVENTS,EVENT_TIME_STATES,distribution_marginals
from .model import LinearDistribution

K=len(STATES)
STATE_EVENT=np.array([EVENTS.index(s[0]) for s in STATES])
STATE_TIME=np.array([EVENT_TIME_STATES.index(s[:2]) for s in STATES])
STATE_DEPTH=np.array([s[2] for s in STATES])
STATE_EXTENSION=np.array([s[3] for s in STATES])


def cohort_weights(frame):
    """Fixed weight at issuance; never divide by future episode length/count.

    A leg can emit at most one DRIVE and one COUNTER per horizon. Dependence is
    handled in descriptive day-block comparisons, not retrospective row weights.
    """
    return np.ones(len(frame),dtype=float)


class Transform:
    def fit(self,frame,columns):
        self.columns=list(columns);x=frame[self.columns].to_numpy(float)
        self.median=np.array([np.median(a[np.isfinite(a)]) if np.isfinite(a).any() else 0 for a in x.T])
        v=np.where(np.isfinite(x),x,self.median)
        self.mean=v.mean(0);self.std=v.std(0);self.std[self.std<1e-6]=1
        return self
    def transform(self,frame):
        x=frame[self.columns].to_numpy(float);missing=~np.isfinite(x)
        v=np.where(missing,self.median,x)
        return np.c_[np.clip((v-self.mean)/self.std,-8,8),missing.astype(float)]
    def receipt(self):return {'columns':self.columns,'median':self.median,'mean':self.mean,'std':self.std,'clip':8}


def row_scores(prob,y):
    m=distribution_marginals(prob);r=np.arange(len(y));tiny=1e-15
    joint=-np.log(np.maximum(tiny,prob[r,y]))
    transition=-np.log(np.maximum(tiny,m['event_time'][r,STATE_TIME[y]]))
    depth=np.mean((m['depth_cdf']-(STATE_DEPTH[y,None]<=np.arange(3)))**2,axis=1)
    extension=np.mean((m['extension_cdf']-(STATE_EXTENSION[y,None]<=np.arange(3)))**2,axis=1)
    event=-np.log(np.maximum(tiny,m['event'][r,STATE_EVENT[y]]))
    conditional=m['event'][:,1:]/np.maximum(tiny,m['event'][:,1:].sum(1,keepdims=True))
    seen=STATE_EVENT[y]>0
    conditional_loss=np.full(len(y),np.nan);acc=conditional_loss.copy()
    conditional_loss[seen]=-np.log(np.maximum(tiny,conditional[r[seen],STATE_EVENT[y[seen]]-1]))
    acc[seen]=(np.argmax(conditional[seen],axis=1)+1==STATE_EVENT[y[seen]])
    return dict(joint_nll=joint,transition_nll=transition,depth_rps=depth,extension_rps=extension,
        structured_loss=.25*joint+transition+.5*depth+.5*extension,event_nll=event,
        conditional_transition_nll=conditional_loss,conditional_transition_accuracy=acc,
        none_brier=(m['event'][:,0]-(STATE_EVENT[y]==0))**2)


def summarize(prob,frame,variant,split):
    known=frame.known.to_numpy(bool);f=frame.loc[known].copy();p=prob[known]
    if not len(f):return {}
    scores=row_scores(p,f.state_index.to_numpy(int));w=cohort_weights(f)
    out=dict(variant=variant,split=split,n=len(f),days=f.date.nunique(),episodes=f.episode_id.nunique(),unknown=int((~known).sum()))
    for name,v in scores.items():
        ok=np.isfinite(v);out[name]=float(np.average(v[ok],weights=w[ok])) if ok.any() else None
    return out


def adapt(prob,frame,config):
    """Correct first-event marginals using only mature out-of-training forecasts.

    The current and previous observed trading dates are retained, with a reset
    at contract changes or >4 calendar days. Each cell contains one snapshot per
    episode (scale, phase, horizon), not many ticks from a single episode.
    """
    if config['history_trading_days']!=2:raise ValueError('This adapter retains current and previous trading date')
    marginal=distribution_marginals(prob)['event'];result=prob.copy()
    events=np.where(frame.known,STATE_EVENT[np.maximum(0,frame.state_index.to_numpy(int))],-1)
    dates=sorted(frame.date.unique());past_date={d:dates[i-1] if i else '' for i,d in enumerate(dates)}
    segment={};seg=0;last=None
    for date in dates:
        symbol=frame.loc[frame.date.eq(date),'symbol'].iloc[0]
        if last and (symbol!=last[1] or (pd.Timestamp(date)-pd.Timestamp(last[0])).days>4):seg+=1
        segment[date]=seg;last=(date,symbol)
    keys=[(r.scale,r.phase,int(r.horizon),segment[r.date]) for r in frame.itertuples()]
    qt=frame.t_ns.to_numpy(np.int64);release=frame.release_ns.to_numpy(np.int64)
    allowed=(frame.split.ne('train')&frame.known&~frame.excluded_main).to_numpy()
    due=np.flatnonzero(allowed);due=due[np.argsort(release[due],kind='stable')]
    history=defaultdict(deque);cursor=0;receipts=[]
    for i in np.argsort(qt,kind='stable'):
        if frame.split.iloc[i]=='train':continue
        t=int(qt[i]);date=frame.date.iloc[i]
        while cursor<len(due) and release[due[cursor]]<t:
            j=int(due[cursor]);history[keys[j]].append(j);cursor+=1
        cell=history[keys[i]];valid_dates={date,past_date[date]}
        while cell and frame.date.iloc[cell[0]] not in valid_dates:cell.popleft()
        n=len(cell);changed=False;max_release=-1
        if n>=config['minimum_episodes']:
            js=np.fromiter(cell,dtype=int)
            if frame.episode_id.iloc[js].nunique()!=n:raise AssertionError('Repeated episode in adaptation cell')
            obs=np.bincount(events[js],minlength=3).astype(float);expected=marginal[js].sum(0)
            pseudo=config['prior_episodes']/3
            ratio=np.clip((obs+pseudo)/(expected+pseudo),.25,4.)
            result[i]=prob[i]*ratio[STATE_EVENT];result[i]/=result[i].sum()
            max_release=int(release[js].max());changed=True
            if max_release>=t:raise AssertionError('Immature feedback')
        receipts.append(dict(origin_id=frame.origin_id.iloc[i],horizon=int(frame.horizon.iloc[i]),
            t_ns=t,date=date,history_episodes=n,changed=changed,max_feedback_ns=max_release,
            oldest_date=frame.date.iloc[cell[0]] if cell else None,segment=segment[date]))
    return result,pd.DataFrame(receipts)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--max-iter',type=int,default=None)
    args=ap.parse_args();source=ROOT/args.input;out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((source/'config.json').read_text());manifest=json.loads((source/'manifest.json').read_text())
    if args.max_iter is not None:cfg['model']['max_iter']=args.max_iter
    for name,sha in manifest['artifacts'].items():check(source/name,sha)
    f=pd.read_parquet(source/'origins.parquet');y=pd.read_parquet(source/'targets.parquet')
    f=f.merge(y.drop(columns=['episode_id','date']),on='origin_id',validate='one_to_many')
    f=f.sort_values(['t_ns','scale','phase','horizon'],kind='stable').reset_index(drop=True)
    f['x_geo_horizon']=np.log(f.horizon/300.)
    dates=sorted(f.date.unique());n=cfg['split']['initial_days'];v=cfg['split']['validation_days']
    split={d:'train' if i<n else 'validation' if i<n+v else 'test' for i,d in enumerate(dates)}
    f['split']=f.date.map(split);f['excluded_main']=f.date.isin(cfg['excluded_main_dates'])
    cutoff=int(pd.Timestamp(dates[n],tz='UTC').value)
    training=f.split.eq('train')&f.known&~f.excluded_main&f.release_ns.lt(cutoff)
    train=f.loc[training];train_y=train.state_index.to_numpy(int);weights=cohort_weights(train)
    columns=[c for c in f if c.startswith('x_')]
    feature_groups={
        'geometry':('x_geo_','x_activity_'),
        'path':('x_geo_','x_activity_','x_path_'),
        'context':('x_geo_','x_activity_','x_path_','x_context_','x_memory_'),
        'schedule':('x_geo_','x_activity_','x_path_','x_context_','x_memory_','x_clock_'),
        'mbo':('x_geo_','x_activity_','x_path_','x_context_','x_memory_','x_clock_','x_mbo_')}
    predictions={};fits={};models={};transforms={}
    counts=np.bincount(train_y,weights=weights/weights.sum()*len(train_y),minlength=K)
    prior=(counts+1/K)/(counts.sum()+1)
    predictions['frequency']=np.tile(prior,(len(f),1))
    dump(out/'protocol.json',{'config':cfg,'input':str(source),'input_manifest_sha256':digest(source/'manifest.json'),
        'nominal_split':split,'actual_days':f.loc[~f.excluded_main].groupby('split').date.nunique().to_dict(),
        'training_cutoff_ns':cutoff,'max_training_release_ns':int(train.release_ns.max()),
        'geometry_contains_generic_activity':True,'models':'linear logits over 73 feasible path states',
        'cohort_weighting':'Each issued phase/horizon forecast has fixed weight one; day blocks for uncertainty only.',
        'selection':'Fixed variants; no winner selected on validation or test; all dates previously researched.'})
    with threadpool_limits(limits=2):
        for name in [*feature_groups,'mbo_joint_nll']:
            started=time.perf_counter();group='mbo' if name=='mbo_joint_nll' else name
            cols=[c for c in columns if c.startswith(feature_groups[group])]
            transform=Transform().fit(train,cols);xtrain=transform.transform(train)
            model=LinearDistribution().fit(xtrain,train_y,weights,
                mode='joint_nll' if name=='mbo_joint_nll' else 'structured',
                max_iter=cfg['model']['max_iter'],l2=cfg['model']['l2'])
            predictions[name]=model.predict_proba(transform.transform(f))
            fits[name]={**model.fit_receipt_,'elapsed_seconds':time.perf_counter()-started}
            transforms[name]=transform.receipt();models[name+'_coef']=model.coef_;models[name+'_intercept']=model.intercept_
            print(json.dumps({'variant':name,**fits[name]}),flush=True)
        for name in ('geometry','mbo'):
            predictions[name+'_recent2'],receipt=adapt(predictions[name],f,cfg['adaptation'])
            receipt.to_parquet(out/(name+'_adaptation.parquet'),index=False)
            print(json.dumps({'adapted':name,'changed':int(receipt.changed.sum()),'rows':len(receipt)}),flush=True)
    np.savez_compressed(out/'predictions.npz',**predictions)
    np.savez_compressed(out/'model_parameters.npz',**models)
    dump(out/'transforms.json',transforms);dump(out/'fits.json',fits)
    f.to_parquet(out/'observations.parquet',index=False)
    metrics=[];daily=[];conditional=[];coherence=[];numerics=[]
    for name,p in predictions.items():
        known=f.known.to_numpy(bool);ix=np.flatnonzero(known)
        selected=p[ix,f.state_index.to_numpy(int)[ix]]
        numerics.append(dict(variant=name,minimum_probability=float(p.min()),
            true_state_probabilities_below_scoring_floor=int((selected<1e-15).sum()),
            max_normalization_error=float(np.max(np.abs(p.sum(1)-1)))))
        for label in ('validation','test'):
            base=f.split.eq(label)&~f.excluded_main
            for h in cfg['horizons_seconds']:
                mask=base&f.horizon.eq(h);metrics.append({**summarize(p[mask],f.loc[mask],name,label),'horizon':h})
            for date,group in f.loc[base].groupby('date'):
                for h in cfg['horizons_seconds']:
                    ix=group.index[group.horizon.eq(h)]
                    daily.append({**summarize(p[ix],f.loc[ix],name,label),'horizon':h,'date':date})
            for fields in (['scale','phase'],['clock_bucket'],['symbol']):
                for key,group in f.loc[base&f.horizon.eq(cfg['primary_horizon'])].groupby(fields):
                    ix=group.index.to_numpy();conditional.append({**summarize(p[ix],group,name,label),
                        'group_fields':','.join(fields),'group':str(key)})
        m=distribution_marginals(p);short=f.index[f.horizon.eq(300)&f.split.eq('test')&~f.excluded_main]
        lookup=f.reset_index().set_index(['origin_id','horizon'])['index']
        long=lookup.loc[[(f.origin_id.iloc[i],900) for i in short]].to_numpy(int)
        dc=m['depth_cdf'][long]-m['depth_cdf'][short]
        uc=m['extension_cdf'][long]-m['extension_cdf'][short]
        coherence.append(dict(variant=name,pairs=len(short),depth_violations=int((dc>1e-8).sum()),
            extension_violations=int((uc>1e-8).sum()),comparisons=3*len(short),
            maximum_depth_violation=float(dc.max()),maximum_extension_violation=float(uc.max())))
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(daily).to_parquet(out/'daily.parquet',index=False)
    pd.DataFrame(conditional).to_csv(out/'conditional_metrics.csv',index=False)
    dump(out/'cross_horizon_prediction_coherence.json',coherence)
    dump(out/'prediction_numerics.json',numerics)
    # Paired day uncertainty is descriptive, not corrected for all comparisons.
    d=pd.DataFrame(daily);rng=np.random.default_rng(cfg['model']['seed']);contrasts=[]
    for variant,baseline in [('path','geometry'),('context','path'),('schedule','context'),('mbo','schedule'),
                             ('mbo','geometry'),('mbo','mbo_joint_nll'),('mbo_recent2','mbo'),('geometry_recent2','geometry')]:
        for h in cfg['horizons_seconds']:
            a=d[(d.variant==variant)&(d.split=='test')&(d.horizon==h)].set_index('date')
            b=d[(d.variant==baseline)&(d.split=='test')&(d.horizon==h)].set_index('date')
            for metric in ('structured_loss','transition_nll','depth_rps','extension_rps','conditional_transition_nll'):
                values=(a[metric]-b[metric]).dropna().to_numpy();boots=values[rng.integers(0,len(values),(999,len(values)))].mean(1)
                contrasts.append(dict(variant=variant,baseline=baseline,horizon=h,metric=metric,days=len(values),
                    mean_difference=float(values.mean()),interval_low=float(np.quantile(boots,.025)),interval_high=float(np.quantile(boots,.975))))
    dump(out/'paired_day_contrasts.json',contrasts)
    dump(out/'manifest.json',{'status':'EXPLORATORY_PROBABILITY_STUDY','input_manifest_sha256':digest(source/'manifest.json'),
        'training_rows':len(train),'rows':len(f),'variants':list(predictions),
        'implementation':{str(p.relative_to(ROOT)):digest(p) for p in Path(__file__).parent.glob('*.py')},
        'artifacts':{p.name:digest(p) for p in out.iterdir() if p.is_file()}})


if __name__=='__main__':main()
