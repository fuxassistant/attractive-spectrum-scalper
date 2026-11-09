"""Independent first-passage/accounting checks over saved diagnostic artifacts."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spectrum.diagnostics.nulls import sign_flipped
from spectrum.market.calendar import MarketCalendar
from experiments.poi_interaction_v1.prepare import dump,digest
from .study import read,organize,features,MEMORY,ROOT,HERE,seed_for_day

NS=10**9


def scalar_race(q,start,ticks,horizon,coverage):
    t=q.available_ns.to_numpy();p=q.bid_nano.to_numpy();a=q.ask_nano.to_numpy();good=q.valid.to_numpy();epoch=q.epoch.to_numpy()
    end=int(t[start])+horizon*NS;last=start;label=0;event=end;event_index=-1;known=True
    for j in range(start+1,len(q)+1):
        nxt=int(t[j]) if j<len(q) else 2**63-1
        gap=int(t[last])+30*NS
        if gap<=min(nxt,end,coverage):
            known=False
            if label==0:label,event,event_index=3,gap,-1
            break
        if coverage<min(nxt,end):
            known=False
            if label==0:label,event,event_index=3,coverage,-1
            break
        if nxt>end:break
        if not good[j] or p[j]<=0 or a[j]<=p[j] or epoch[j]!=epoch[start]:
            known=False
            if label==0:label,event,event_index=3,nxt,j
            break
        delta=int(p[j])-int(p[start])
        if label==0 and abs(delta)>=ticks*100_000_000:label,event,event_index=(1 if delta>0 else 2),nxt,j
        last=j
    return label,event,event_index,known,(int(p[last])-int(p[start]))/NS


def verify_models(frame,scores,cfg):
    k=cfg['primary_race_ticks'];y=frame[f'y{k}_label'].to_numpy().copy();side=frame.approach_side.to_numpy()
    for i in range(len(y)):
        if side[i]==-1 and y[i] in (1,2):y[i]=3-y[i]
    mask=frame.date.eq(cfg['dates'][1]).to_numpy()&frame.donor_known.to_numpy()&(y!=3)
    for model in ('frequency','geometry','own','foreign'):
        p=frame.loc[mask,[f'p_{model}_{i}' for i in range(3)]].to_numpy();labels=y[mask]
        assert np.all(np.isfinite(p)) and np.max(np.abs(p.sum(axis=1)-1))<1e-12
        nll=sum(-np.log(p[i,int(v)]) for i,v in enumerate(labels))/len(labels)
        brier=sum(sum((p[i,j]-int(v==j))**2 for j in range(3)) for i,v in enumerate(labels))/len(labels)
        assert abs(nll-scores[model]['nll'])<1e-12
        assert abs(brier-scores[model]['brier'])<1e-12


def run(data,out):
    data=Path(data);cfg=read(data/'protocol.json')['config'];manifest=read(data/'manifest.json')
    assert digest(HERE/'config.json')==manifest['config_sha256']
    for relative,sha in manifest['artifacts'].items():assert digest(data/relative)==sha,relative
    results=read(data/'summary.json')['results'];calendar=MarketCalendar();checks=[];prefixes=[]
    for source in manifest['sources']:
        date=source['date'];path=Path(source['path']);assert digest(path)==source['sha256']
        base=pd.read_parquet(path);s,inverse=np.unique(base.available_ns.to_numpy()//NS,return_inverse=True)
        base['valid'] &= ~calendar.closed(s*NS)[inverse];meta=read(path.parent/'manifest.json');coverage=int(meta['input']['end_ns'])
        selection=int(meta['input']['selection']['selection_available_ns'])
        for result in results:
            seed=result['seed'];q=base if seed is None else base.copy()
            if seed is not None:
                b,_=sign_flipped(base.bid_nano.to_numpy(),base.available_ns.to_numpy(),base.valid.to_numpy(),base.epoch.to_numpy(),seed=seed_for_day(seed,date))
                q['bid_nano']=b;q['ask_nano']=b+base.ask_nano.to_numpy()-base.bid_nano.to_numpy()
            frame=pd.read_parquet(data/(result['path']+'.parquet'));f=frame.loc[frame.date.eq(date)]
            sample=f.sort_values('origin_id').iloc[np.linspace(0,len(f)-1,min(16,len(f)),dtype=int)]
            for row in sample.to_dict('records'):
                for ticks in cfg['race_ticks']:
                    got=scalar_race(q,int(row['origin_index']),ticks,cfg['horizon_seconds'],coverage)
                    expected=tuple(row[f'y{ticks}_{k}'] for k in ('label','event_ns','event_index','horizon_known','close_delta'))
                    assert got==expected,(result['path'],row['origin_id'],ticks,got,expected)
            checks.append(dict(date=date,path=result['path'],scalar_races=len(sample)*len(cfg['race_ticks'])))
            print(json.dumps(dict(date=date,path=result['path'],scalar_races=checks[-1]['scalar_races'])),flush=True)
            if seed is None:
                row=f.iloc[len(f)//2];ix=int(row.origin_index);now=int(row.t_ns)
                obs,_=organize(q.iloc[:ix+1],date,selection,now,cfg);past=features(q.iloc[:ix+1],obs)
                rebuilt=past.loc[past.origin_id.eq(row.origin_id)].iloc[0]
                for col in ('prior_visits','previous_dwell_seconds','absence_seconds','position_relative','motion30','rms30','quotes30',*['own_'+c for c in MEMORY]):
                    assert abs(float(row[col])-float(rebuilt[col]))<1e-10,(date,col)
                prefixes.append(dict(date=date,origin_id=row.origin_id,source_ordinal=int(row.source_ordinal)))
    for result in results:
        frame=pd.read_parquet(data/(result['path']+'.parquet'));verify_models(frame,result['models'],cfg)
        lookup=frame.set_index('origin_id')
        for row in frame.loc[frame.donor_known].itertuples():
            donor=lookup.loc[row.donor_id]
            assert int(donor.t_ns)<row.t_ns and donor.zone_low_nano!=row.zone_low_nano and donor.approach_side==row.approach_side
            for name in MEMORY:assert getattr(row,'foreign_'+name)==donor['own_'+name]
    root=HERE.parent.parent
    result=dict(status='VERIFIED_BOUNDED_NULL_PILOT',artifact_hashes=len(manifest['artifacts']),
        scalar_races=sum(r['scalar_races'] for r in checks),checks=checks,native_prefixes=prefixes,
        model_score_tables_verified=len(results),
        code_sha256={p.relative_to(root).as_posix():digest(p) for p in [*HERE.rglob('*.py'),root/'spectrum/diagnostics/nulls.py',HERE/'config.json']},
        limits=['Selected races independently rescanned; not every target.','Two native origin prefixes rebuilt.',
                'Statistical validity is narrower than computational verification. No fresh holdout or full monetary sensitivity certification.'])
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);dump(out,result)
    print(json.dumps(dict(status=result['status'],scalar_races=result['scalar_races'],artifacts=result['artifact_hashes'])),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.data,a.out)
