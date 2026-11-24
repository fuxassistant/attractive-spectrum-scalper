"""Does the observed history of the actual two walls improve admission at fixed clock and cost?"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from . import corridor_learning as cl
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

# Eight training actions, two distinct scales, two geometries and two return tactics on the nearer side.
CATALOG=np.flatnonzero((cl.INDEX[:,0]!=0)&np.isin(cl.INDEX[:,2],[1,2])&(cl.INDEX[:,3]==0))
FORMS=["none","true","outward","inward","stale","recent","all","donor"]


def place_data(root,base):
    days=[]
    for d in np.unique(base.dates):
        with np.load(root/(d+".npz")) as f:
            if not np.array_equal(base.stamps[base.dates==d],f["time"]):
                raise ValueError("Position of the time grid changed")
            days.append(f["place"])
    return np.concatenate(days)


def design(c,p,rows,a,form,donors):
    x=cl.matrix(c,rows,a,"clock_life")
    if form=="none":return x
    s,tilt=cl.INDEX[a,:2].T
    place=p[donors[rows] if form=="donor" else rows,s,tilt]
    # Each edge has its own maturity and missingness. Outward and inward use the same displacement.
    if form in ["true","donor"]:extra=place[:,:,0,:]
    elif form=="outward":extra=place[:,:,1,:]
    elif form=="inward":extra=place[:,:,2,:]
    elif form=="stale":extra=place[:,:,3,:]
    elif form=="recent":
        # Cumulative counts are stored on log1p scale. Invert before subtracting to get 15-minute increments.
        count_cols=[0,1,2,5,6]
        now=np.expm1(place[:,:,0,:][:,:,count_cols]);earlier=np.expm1(place[:,:,3,:][:,:,count_cols])
        extra=np.concatenate([np.log1p(np.maximum(0,now-earlier)),place[:,:,0,7:11]],axis=-1)
    else:extra=place.reshape(len(rows),2,-1)
    return np.column_stack([x,np.nan_to_num(extra.reshape(len(rows),-1),nan=-1000.)])


def donor_map(c,seed):
    out=np.arange(len(c.dates))
    rng=np.random.default_rng(seed)
    hour=c.stamps//(3600*cl.NS)%24
    for ids in pd.DataFrame(dict(d=c.dates,b=hour//3)).groupby(["d","b"]).indices.values():
        if len(ids)>1:out[ids]=np.roll(ids,int(rng.integers(1,len(ids))))
    return out


def fit(c,p,idx,form,seed,depth,method):
    rows=np.repeat(idx,len(CATALOG));a=np.tile(CATALOG,len(idx))
    y=c.y[rows,a]
    good=cl.feasible(c,rows,a)&np.isfinite(y[:,1])
    rows,a,y=rows[good],a[good],y[good]
    s,tilt=cl.INDEX[a,:2].T
    risk=np.maximum(.5,.25*c.x[rows,s,tilt,0])
    net=y[:,1]
    target=net/risk if method=="net" else np.column_stack([np.maximum(net,0),np.maximum(-net,0)])/risk[:,None]
    model=CatBoostRegressor(depth=depth,iterations=180 if depth==4 else 300,learning_rate=.045,
        loss_function="RMSE" if method=="net" else "MultiRMSE",l2_leaf_reg=12,
        thread_count=2,allow_writing_files=False,verbose=False,random_seed=37)
    _,inv,counts=np.unique(c.dates[rows],return_inverse=True,return_counts=True)
    wt=1/counts[inv]
    model.fit(design(c,p,rows,a,form,donor_map(c,seed)),target,sample_weight=wt/wt.mean())
    return model


def predict(c,p,idx,model,form,seed,method):
    score=np.full((len(idx),len(CATALOG)),-np.inf,dtype=np.float32)
    donors=donor_map(c,seed)
    for j,arm in enumerate(CATALOG):
        a=np.full(len(idx),arm);ok=cl.feasible(c,idx,a)
        rows=idx[ok]
        if not len(rows):continue
        fitted=model.predict(design(c,p,rows,a[ok],form,donors),thread_count=1)
        if method!="net":fitted=np.maximum(0,fitted[:,0])-np.maximum(0,fitted[:,1])
        s,tilt=cl.INDEX[arm,:2]
        score[ok,j]=np.round(fitted*np.maximum(.5,.25*c.x[rows,s,tilt,0]),7)
    return score


def choose(scores,margin):
    picked=CATALOG[scores.argmax(1)]
    picked[scores.max(1)<=margin]=-1
    return picked


def schedule():
    fixed=[(f,0,d,m) for d,m in [(4,"net"),(4,"hurdle"),(6,"net"),(6,"hurdle")] for f in FORMS[:-1]]
    return fixed+[("donor",710+i,d,m) for i in range(32) for d,m in [(4,"net"),(4,"hurdle"),(6,"net"),(6,"hurdle")]]


def run(corpus,place,out,cutoff):
    c=cl.load(corpus,True)
    if max(c.dates)>="2026-03-01":raise ValueError("Expected development only")
    p=place_data(place,c)
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(corpus=sha256(corpus/"complete.json"),places=sha256(place/"complete.json"),source=sha256(Path(__file__)),
             parent=sha256(Path(cl.__file__)),arms=CATALOG.tolist(),trials=schedule(),folds=cl.FOLDS,
             cutoff=cutoff,rule="Compare true-only vs same-budget none/shifted/stale and four-fit donor seed groups; choose pre-March")
    protocol=out/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())!=json.loads(json.dumps(cfg)):
        raise ValueError("Version mismatch")
    write_json(protocol,cfg)
    for i,(form,seed,depth,method) in enumerate(schedule()):
        dest=out/("trial_%03d.parquet"%i)
        if dest.exists():continue
        if pd.Timestamp.now(tz="UTC")>=pd.Timestamp(cutoff):break
        start=time.perf_counter();blocks=[]
        for lo,hi in cl.FOLDS:
            idx=np.flatnonzero((c.dates>=lo)&(c.dates<hi))
            m=fit(c,p,np.flatnonzero(c.dates<lo),form,seed,depth,method)
            scores=predict(c,p,idx,m,form,seed,method)
            for margin in cl.MARGINS:
                blocks.append(cl.summary(cl.ledger(c,idx,choose(scores,margin))).assign(margin=margin))
        temp=dest.with_suffix(".partial")
        pd.concat(blocks,ignore_index=True).to_parquet(temp,index=False);temp.replace(dest)
        print(i,form,depth,method,round(time.perf_counter()-start,1),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for name in ["corpus","place","out"]:a.add_argument(name,type=Path)
    a.add_argument("--cutoff",default="2026-11-18T10:35:00Z")
    v=a.parse_args();run(v.corpus,v.place,v.out,v.cutoff)
