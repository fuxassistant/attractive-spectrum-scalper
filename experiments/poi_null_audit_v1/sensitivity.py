"""Planted-signal calibration at a rebuilt POI contact, not market evidence.

Independent future tapes share a causal, observable contact prefix. Delta changes
the conditional law after that origin; prefix identity is deliberate. This tests
the contact/race/learning chain, not the full monetary edge_diagnostics contract.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from experiments.poi_interaction_v1.prepare import dump,digest
from .study import organize,features,read,HERE
from .race import races

NS=10**9


def rebuilt_prefix(seed,cfg):
    rng=np.random.default_rng(seed)
    # Repeated completed visits, then a fresh contact; only past prices here.
    values=[]
    for _ in range(4):
        values.extend([103.0]*int(rng.integers(10,16)))
        values.extend([100.5]*int(rng.integers(10,16)))
    values.extend([103.0]*15);values.append(100.5)
    start=int(pd.Timestamp('2026-08-24T07:00:00Z').value);p=np.rint(np.array(values)*NS).astype(np.int64)
    q=pd.DataFrame(dict(available_ns=start+np.arange(len(p))*NS,bid_nano=p,ask_nano=p+200_000_000,
                        valid=True,epoch=0,source_ordinal=np.arange(len(p))))
    obs,_=organize(q,'2026-08-24',start,int(q.available_ns.iloc[-1]),cfg)
    f=features(q,obs);origin=f.loc[f.origin_index.eq(len(q)-1)]
    assert len(origin)==1 and int(origin.prior_visits.iloc[0])>=3
    return q,origin.iloc[0].to_dict()


def future_tapes(uniform,state,delta,orientation,prefix):
    n,steps=uniform.shape;prob=.5+orientation*delta*2/(2*.1*120)*state[:,None]
    increments=np.where(uniform<prob,100_000_000,-100_000_000).astype(np.int64)
    paths=np.empty((n,steps+1),np.int64);paths[:,0]=int(prefix.bid_nano.iloc[-1]);paths[:,1:]=paths[:,[0]]+np.cumsum(increments,axis=1)
    width=steps+1;size=n*width
    q=pd.DataFrame(dict(available_ns=np.arange(size,dtype=np.int64)*NS,
        bid_nano=paths.ravel(),ask_nano=paths.ravel()+200_000_000,valid=True,
        epoch=np.repeat(np.arange(n,dtype=np.int64),width),source_ordinal=np.arange(size,dtype=np.int64)))
    return q,np.arange(n,dtype=np.int64)*width,paths


def evaluate(uniform,x1,x2,prefix,delta,orientation,mode='linear'):
    state=x1 if mode=='linear' else x1*x2
    q,origins,paths=future_tapes(uniform,state,delta,orientation,prefix)
    y=races(q,origins,distance_ticks=20,horizon_seconds=120,coverage_end_ns=int(q.available_ns.iloc[-1]))
    assert y['horizon_known'].all() and (y['label']!=3).all()
    # Market order at first quote >100ms; close request at origin+120s, fill at +121s.
    gross=(paths[:,121]-paths[:,1])/NS
    split=len(origins)//2;target=y['label'];prior=(np.bincount(target[:split],minlength=3)+1)/(split+3)
    baseline=-np.log(prior[target[split:]])
    result=[]
    recipes=[('linear',np.c_[x1,x2])] if mode=='linear' else [('xor_unavailable',np.c_[x1,x2]),('xor_available',np.c_[x1,x2,x1*x2])]
    for name,x in recipes:
        model=LogisticRegression(C=1,max_iter=500).fit(x[:split],target[:split]);raw=model.predict_proba(x[split:])
        p=np.full((len(raw),3),1e-12);p[:,model.classes_]=raw;p/=p.sum(axis=1,keepdims=True)
        losses=-np.log(p[np.arange(len(p)),target[split:]]);gain=baseline-losses
        se=float(gain.std(ddof=1)/np.sqrt(len(gain)));z=float(gain.mean()/se) if se>0 else 0.
        side=np.where(p[:,1]>p[:,2],1,-1);net=side*gross[split:]-.5
        net_se=float(net.std(ddof=1)/np.sqrt(len(net)))
        correct=float(np.mean(side==orientation*state[split:]))
        result.append(dict(recipe=name,delta_R=delta,orientation=orientation,known=int(len(target)),
            score_gain=float(gain.mean()),score_z=z,detected=z>norm.ppf(.95),
            side_matches_oracle=correct,mean_net=float(net.mean()),net_z=float(net.mean()/net_se),
            economic_detected=net.mean()>norm.ppf(.95)*net_se,
            expected_oracle_gross=2*delta,expected_oracle_net=2*delta-.5,
            null_mean_raw_gross=float(gross[split:].mean())))
    return result


def run(out,seeds=None):
    cfg=read(HERE/'config.json');spec=cfg['sensitivity'];nseeds=spec['seeds'] if seeds is None else seeds
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    protocol=dict(config_sha256=digest(HERE/'config.json'),seeds=nseeds,train_paths=2000,test_paths=2000,
        tick_per_oz=.1,risk_per_oz=2,horizon_seconds=120,latency_ms=100,spread_per_oz=.2,fee_per_oz=.3,
        total_cost_per_oz=.5,delta_R=spec['delta_R'],state='Independent observable X1,X2 at origin; linear X1 or XOR X1*X2',
        law='Independent +/- one tick each second, P(up)=(1+orientation*delta*R*state/(120*tick))/2. Same uniforms across effects.',
        scope='Rebuild a causal repeated-POI prefix per seed; independently regenerate every coherent future tape. Prefix has no drift by construction. Not full market feature/execution/monetary certification.',
        independent_sampling='Each generated trajectory is independent; train and test futures do not overlap.',
        decision='One-sided paired score-gain z>1.64485. Null FPs <=10/100. Report power curve; no market inference.')
    dump(out/'protocol.json',protocol);rows=[];prefixes=[]
    for seed in range(nseeds):
        prefix,obs=rebuilt_prefix(seed,cfg);prefixes.append(dict(seed=seed,quotes=len(prefix),origin_id=obs['origin_id'],prior_visits=obs['prior_visits']))
        rng=np.random.default_rng(10000+seed);x1=rng.choice([-1,1],4000);x2=rng.choice([-1,1],4000);uniform=rng.random((4000,121))
        for delta in spec['delta_R']:
            for orientation in ([1] if delta==0 else spec['signs']):
                for r in evaluate(uniform,x1,x2,prefix,delta,orientation):rows.append(dict(seed=seed,**r))
        for orientation in spec['signs']:
            for r in evaluate(uniform,x1,x2,prefix,.6,orientation,'xor'):rows.append(dict(seed=seed,**r))
        if (seed+1)%10==0:print(json.dumps(dict(phase='DELTA',seeds=seed+1)),flush=True)
    frame=pd.DataFrame(rows);frame.to_parquet(out/'replicates.parquet',index=False);groups=[]
    for (recipe,delta,orientation),g in frame.groupby(['recipe','delta_R','orientation']):
        n=len(g);success=int(g.detected.sum());p=success/n;z=1.96;center=(p+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        groups.append(dict(recipe=recipe,delta_R=float(delta),orientation=int(orientation),seeds=n,
            detected=success,power=p,power_wilson95=[center-half,center+half],economic_detected=int(g.economic_detected.sum()),
            mean_score_gain=float(g.score_gain.mean()),mean_side_matches_oracle=float(g.side_matches_oracle.mean()),
            mean_net=float(g.mean_net.mean()),oracle_expected_net=float(g.expected_oracle_net.iloc[0])))
    null=next(g for g in groups if g['recipe']=='linear' and g['delta_R']==0)
    full=nseeds==100;status='BOUNDED_CONTACT_SENSITIVITY_MEASURED' if full else 'SMOKE_ONLY'
    result=dict(status=status,null_false_positives=null['detected'],null_gate_pass=full and null['detected']<=10,
        groups=groups,prefixes=prefixes,scope=protocol['scope'],
        original_edge_diagnostics_v1_status='PROPOSED_NOT_RUN: this narrower contact/race study does not fulfill its full ATR/zone/money/replay chain.')
    dump(out/'summary.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seeds',type=int);a=p.parse_args();run(a.out,a.seeds)
