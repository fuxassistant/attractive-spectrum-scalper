"""A predeclared native POI pilot; exposed dates, conditional nulls, no economics."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from spectrum.diagnostics.nulls import sign_flipped
from spectrum.market.calendar import MarketCalendar
from experiments.mechanical_lab.data import source_for
from experiments.poi_interaction_v1.prepare import dump,digest,admit_contacts,support_segments
from experiments.zone_episode_lab.episodes import build_episodes
from .race import races,LABELS

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent;NS=10**9
BASE=['position_relative','motion30','rms30','quotes30','spread','clock_sin','clock_cos','window_known']
MEMORY=['visits','last_dwell','three_dwell','absence']


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def seed_for_day(seed,date):
    """Independent deterministic streams across dates; seed couples only recipes."""
    return int.from_bytes(hashlib.sha256(f'POI_NULL_V1:{seed}:{date}'.encode()).digest()[:8],'little')


def organize(q,date,selection,coverage,cfg):
    events,episodes=build_episodes(q,end_ns=coverage+1,price_basis='bid',bin_ticks=cfg['bin_ticks'],
        departure_ticks=cfg['departure_ticks'],confirmation_seconds=cfg['confirmation_seconds'],
        max_quote_age_seconds=cfg['max_quote_age_seconds'],symmetric_departure=True)
    audit,obs=admit_contacts(q,events,episodes,date=date,selection_ns=selection,config=cfg)
    return obs,audit


def features(q,obs):
    """Past geometry/activity separated from place history; no future label read."""
    if not len(obs):return obs
    result=obs.copy();t=q.available_ns.to_numpy(np.int64);p=q.bid_nano.to_numpy(np.int64)
    ix=obs.origin_index.to_numpy(np.int64);left=np.searchsorted(t,t[ix]-30*NS,'left')
    seg,good=support_segments(q)
    known=(t[ix]-t[0]>=30*NS)&(seg[left]==seg[ix])&good[left]
    change=np.diff(p).astype(float)/NS
    variance=np.r_[0,np.cumsum(change**2)];rms=np.sqrt(np.maximum(0,variance[ix]-variance[left]))
    motion=(p[ix]-p[left])/NS/np.maximum(.1,rms)
    result['position_relative']=np.where(obs.approach_side.eq(1),1-obs.position_in_zone,obs.position_in_zone)
    result['motion30']=np.where(known,motion*obs.approach_side,0)
    result['rms30']=np.where(known,np.log1p(rms),0)
    result['quotes30']=np.where(known,np.log1p(ix-left),0)
    result['window_known']=known.astype(float);result['spread']=obs.spread_per_oz
    seconds=(obs.t_ns.to_numpy(np.int64)%(86400*NS))/NS
    result['clock_sin']=np.sin(2*np.pi*seconds/86400);result['clock_cos']=np.cos(2*np.pi*seconds/86400)
    result['own_visits']=np.log1p(obs.prior_visits)
    result['own_last_dwell']=np.log1p(obs.previous_dwell_seconds)
    result['own_three_dwell']=[np.log1p(sum(v['dwell_seconds'] for v in json.loads(s))) for s in obs.prior_visits_json]
    result['own_absence']=np.log1p(obs.absence_seconds)
    return result


def foreign_memory(frame):
    """Nearest earlier other-place donor; geometry-only distance, never labels."""
    f=frame.sort_values(['t_ns','source_ordinal']).reset_index(drop=True).copy()
    match=f[['position_relative','rms30','clock_sin','clock_cos']].to_numpy(float)
    times=f.t_ns.to_numpy(np.int64);side=f.approach_side.to_numpy();price=f.zone_low_nano.to_numpy()
    own=f[['own_'+c for c in MEMORY]].to_numpy(float);foreign=np.full_like(own,np.nan);donors=np.full(len(f),-1)
    for i in range(len(f)):
        pool=np.flatnonzero((times[:i]<times[i])&(side[:i]==side[i])&(price[:i]!=price[i]))
        if len(pool)<5:continue
        d=((match[pool]-match[i])**2).sum(axis=1)
        j=int(pool[np.argmin(d)]);foreign[i]=own[j];donors[i]=j
    for k,c in enumerate(MEMORY):f['foreign_'+c]=foreign[:,k]
    f['donor_id']=[None if j<0 else str(f.origin_id.iloc[j]) for j in donors]
    f['donor_ns']=[-1 if j<0 else int(times[j]) for j in donors]
    f['donor_price']=[0 if j<0 else int(price[j]) for j in donors]
    f['donor_known']=donors>=0
    return f


def attach_targets(q,frame,cfg,coverage):
    f=frame.copy()
    for ticks in cfg['race_ticks']:
        y=races(q,f.origin_index,distance_ticks=ticks,horizon_seconds=cfg['horizon_seconds'],coverage_end_ns=coverage)
        for key,value in y.items():f[f'y{ticks}_{key}']=value
    return f


def fit_scores(frame,cfg):
    """Fixed models train on date 1, mature labels only; evaluate exposed date 2."""
    f=frame.copy();k=cfg['primary_race_ticks'];y=f[f'y{k}_label'].to_numpy().copy()
    # Orient outcome to the approach, while preserving the raw UP/DOWN label.
    down=f.approach_side.eq(-1).to_numpy();y=np.where(down&(y==1),2,np.where(down&(y==2),1,y))
    train=(f.date==cfg['dates'][0])&f.donor_known&(y!=3)
    test=(f.date==cfg['dates'][1])&f.donor_known&(y!=3)
    cutoff=int(pd.Timestamp(cfg['dates'][1],tz='UTC').value)
    train &= f[f'y{k}_label_available_ns']<cutoff
    scores={};predictions={};yt=y[test]
    if train.sum()<20 or test.sum()<20: return dict(status='INSUFFICIENT_SUPPORT'),f
    prior=(np.bincount(y[train],minlength=3)+1)/(train.sum()+3)
    for name,cols in [('frequency',[]),('geometry',BASE),('own',BASE+['own_'+c for c in MEMORY]),('foreign',BASE+['foreign_'+c for c in MEMORY])]:
        if not cols:prob=np.tile(prior,(test.sum(),1))
        else:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=cfg['model_C'],max_iter=1000,random_state=0))
            model.fit(f.loc[train,cols],y[train]);raw=model.predict_proba(f.loc[test,cols]);prob=np.full((test.sum(),3),1e-12)
            prob[:,model[-1].classes_.astype(int)]=raw;prob/=prob.sum(axis=1,keepdims=True)
        prob=np.clip(prob,1e-12,1);prob/=prob.sum(axis=1,keepdims=True)
        resolved=yt!=0;direction=prob[:,1]/np.maximum(1e-12,prob[:,1]+prob[:,2])
        dnll=-np.where(yt[resolved]==1,np.log(direction[resolved]),np.log1p(-np.minimum(direction[resolved],1-1e-12)))
        scores[name]=dict(n_train=int(train.sum()),n_test=int(test.sum()),n_direction=int(resolved.sum()),
            nll=float(-np.log(prob[np.arange(len(yt)),yt]).mean()),
            brier=float(((prob-np.eye(3)[yt])**2).sum(axis=1).mean()),direction_nll=float(dnll.mean()) if len(dnll) else None)
        for j in range(3):f.loc[test,f'p_{name}_{j}']=prob[:,j]
        predictions[name]=prob
    scores['contrasts']=dict(own_minus_geometry=scores['own']['nll']-scores['geometry']['nll'],
                            own_minus_foreign=scores['own']['nll']-scores['foreign']['nll'])
    scores['scope']='One exposed evaluation day. No confidence interval, model selection or fresh predictive admission.'
    return scores,f


def summarize(frame,cfg):
    result={}
    for ticks in cfg['race_ticks']:
        y=frame[f'y{ticks}_label'];known=frame[f'y{ticks}_horizon_known'];resolved=y.isin([1,2])
        result[str(ticks)]=dict(contacts=len(frame),labels={LABELS[int(k)]:int(v) for k,v in y.value_counts().items()},
            upper_fraction_resolved=float(y[resolved].eq(1).mean()) if resolved.any() else None,
            rejection_fraction_resolved=float(((y==1)&frame.approach_side.eq(1)|(y==2)&frame.approach_side.eq(-1))[resolved].mean()) if resolved.any() else None,
            median_event_seconds=float(((frame.loc[resolved,f'y{ticks}_event_ns']-frame.loc[resolved,'t_ns'])/NS).median()) if resolved.any() else None,
            horizon_known=int(known.sum()),mean_horizon_bid_delta=float(frame.loc[known,f'y{ticks}_close_delta'].mean()) if known.any() else None)
    return result


def run(out):
    cfg=read(HERE/'config.json');out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'scenes').mkdir()
    dump(out/'protocol.json',dict(config=cfg,sha256=digest(HERE/'config.json'),base_commit='2670d57',scope='EXPOSED_DIAGNOSTIC',
        seed_rule='SHA256(POI_NULL_V1:seed:date), first eight bytes little endian; independent daily streams',
        code_sha256={p.name:digest(p) for p in HERE.glob('*.py')}))
    native={};sources=[];calendar=MarketCalendar()
    for date in cfg['dates']:
        src=source_for(date,cfg['route']);path=Path(src['market'])/'quotes.parquet';manifest=read(path.parent/'manifest.json')
        assert digest(path)==manifest['payloads']['quotes.parquet']
        q=pd.read_parquet(path);seconds,inverse=np.unique(q.available_ns.to_numpy()//NS,return_inverse=True)
        q['valid'] &= ~calendar.closed(seconds*NS)[inverse]
        coverage=int(manifest['input']['end_ns']);selection=int(src['entry']['selection']['selection_available_ns'])
        native[date]=(q,coverage,selection);sources.append(dict(date=date,path=str(path),sha256=digest(path),quotes=len(q)))
    results=[];scenes=[]
    for seed in [None,*cfg['null_seeds']]:
        label='real' if seed is None else f'null_{seed:02d}';began=time.perf_counter();parts=[];scene_tapes={}
        for date,(base,coverage,selection) in native.items():
            q=base if seed is None else base.copy()
            if seed is not None:
                bid,segments=sign_flipped(base.bid_nano.to_numpy(),base.available_ns.to_numpy(),base.valid.to_numpy(),base.epoch.to_numpy(),seed=seed_for_day(seed,date))
                width=base.ask_nano.to_numpy()-base.bid_nano.to_numpy();q['bid_nano']=bid;q['ask_nano']=bid+width
            obs,admission=organize(q,date,selection,coverage,cfg);f=features(q,obs)
            # Selection only reads X; target evaluation occurs afterwards.
            ids=sorted(f.origin_id,key=lambda v:hashlib.sha256(v.encode()).hexdigest())[:2] if seed in (None,0) else []
            for oid in ids:
                row=f.loc[f.origin_id.eq(oid)].iloc[0];t=int(row.t_ns);a=max(0,int(np.searchsorted(q.available_ns,t-180*NS))-1)
                b=int(np.searchsorted(q.available_ns,t+cfg['horizon_seconds']*NS,side='right'))
                scene_tapes[oid]=(q.iloc[a:b].copy(),a)
            parts.append(attach_targets(q,f,cfg,coverage))
        frame=foreign_memory(pd.concat(parts,ignore_index=True));scores,frame=fit_scores(frame,cfg)
        frame.to_parquet(out/(label+'.parquet'),index=False)
        result=dict(path=label,seed=seed,stats=summarize(frame,cfg),models=scores,seconds=time.perf_counter()-began)
        results.append(result);dump(out/(label+'.json'),result)
        for oid,(tape,offset) in scene_tapes.items():
            row=frame.loc[frame.origin_id.eq(oid)].iloc[0].to_dict();sid=f'scene_{len(scenes)+1:02d}'
            tape.to_parquet(out/'scenes'/(sid+'.parquet'),index=False)
            dump(out/'scenes'/(sid+'.json'),dict(row=row,source_offset=offset,path=label,selection='X-only origin hash, two per date per path'))
            scenes.append(dict(id=sid,path=label,date=row['date'],title=pd.Timestamp(int(row['t_ns']),unit='ns',tz='UTC').strftime('%Y-%m-%d %H:%M:%S UTC')))
        print(json.dumps(dict(path=label,contacts=len(frame),seconds=result['seconds'],models=scores.get('contrasts'))),flush=True)
    dump(out/'catalog.json',dict(scenes=scenes,config=cfg))
    primary=str(cfg['primary_race_ticks']);real=results[0];nulls=results[1:]
    rank={}
    for contrast in ('own_minus_geometry','own_minus_foreign'):
        observed=real['models']['contrasts'][contrast];values=[r['models']['contrasts'][contrast] for r in nulls]
        rank[contrast]=dict(real=observed,null_median=float(np.median(values)),lower_rank=(1+sum(v<=observed for v in values))/(len(values)+1),
                           interpretation='Descriptive conditional surrogate rank, not a population p-value or trading admission.')
    summary=dict(status='COMPLETE_EXPOSED_NULL_PILOT',results=results,contrasts=rank,
                 limits=['Two exposed dates; only one evaluation day.','Null rebuilds its own opportunities; populations are not identical trades.',
                         'Foreign donor matches observed geometry; conditional exchangeability is not guaranteed.',
                         'Preserved spreads are descriptive metadata; synthetic price paths have no coherent MBO flow.'])
    dump(out/'summary.json',summary)
    dump(out/'manifest.json',dict(config_sha256=digest(HERE/'config.json'),sources=sources,
        artifacts={p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()}))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
