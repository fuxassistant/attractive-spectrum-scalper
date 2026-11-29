"""Action-conditional value model for opening a range game, including cash and unfilled orders."""
import argparse
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from . import corridor_data as cd
from .build import write_json
from .profit_search import FOLDS
from experiments.amplitude_oracle_v1.run import sha256

INDEX=np.array(list(itertools.product(range(3),range(2),range(len(cd.TACTICS)),range(3))))
MARGINS=[0.,.06,.20]
REPS=["geometry","life","clock_life","multi","scrambled_life"]
NS=1_000_000_000


@dataclass
class Corpus:
    dates: np.ndarray
    stamps: np.ndarray
    x: np.ndarray
    clocks: np.ndarray
    y: object
    donors: np.ndarray


def load(root,with_y):
    dates=sorted(json.loads((root/"complete.json").read_text()))
    days=[];stamps=[];states=[];outcomes=[]
    for d in dates:
        with np.load(root/(d+".npz")) as arr:
            t=arr["time"]
            stamps.append(t);days.append(np.repeat(d,len(t)));states.append(arr["x"])
            if with_y:
                outcomes.append(arr["y"].reshape(len(t),len(INDEX),len(cd.METRICS)))
    dates=np.concatenate(days);t=np.concatenate(stamps)
    utc=pd.to_datetime(t,utc=True)
    venue=[]
    for tz,anchors in [("Asia/Shanghai",[540,615,855]),("Europe/London",[480,630,900,960]),
                       ("America/New_York",[500,510,570,600,809])]:
        local=utc.tz_convert(tz)
        minute=np.asarray(local.hour*60+local.minute)
        venue.extend([np.clip(minute-anchor,-90,90)/90 for anchor in anchors])
    hour=np.asarray(utc.hour);minute=np.asarray(utc.minute)
    clocks=np.column_stack([np.sin((hour+minute/60)*np.pi/12),np.cos((hour+minute/60)*np.pi/12)]+venue)
    # Within each date and 3-hour block, reassign ONLY past-life features; ablation has no execution use.
    donors=np.arange(len(t)); rng=np.random.default_rng(61023)
    for idx in pd.DataFrame({"date":dates,"bin":hour//3}).groupby(["date","bin"]).indices.values():
        donors[idx]=np.roll(idx,int(rng.integers(1,len(idx))) if len(idx)>1 else 0)
    return Corpus(dates,t,np.concatenate(states),clocks.astype(np.float32),
                  np.concatenate(outcomes) if with_y else None,donors)


def matrix(c,rows,actions,rep):
    scale,tilt,tactic,side=INDEX[actions].T
    geo=c.x[rows,scale,tilt]
    parts=[geo[:,[0,1,2,19,23]],scale,tilt,cd.TACTICS[tactic],side]
    if rep!="geometry":
        hist=c.x[c.donors[rows],scale,tilt] if rep=="scrambled_life" else geo
        parts.append(hist[:,3:23])
    if rep in ("clock_life","multi"):
        parts.append(c.clocks[rows])
    if rep=="multi":
        # All scales and both slopes are available before the order and retain independent support masks.
        parts.append(c.x[rows][:,:,:,[0,1,2,5,6,11,15,16,17,18]].reshape(len(rows),-1))
    return np.nan_to_num(np.column_stack(parts).astype("float32"),nan=-1000.)


def series(c,rows,actions):
    return c.y[rows,actions]


def feasible(c,rows,actions):
    s,shape=INDEX[actions,:2].T
    return np.isfinite(c.x[rows,s,shape,0])


def candidates():
    specs=[]
    for wave,(depth,iterations,max_rows) in enumerate([(4,160,90000),(6,260,135000),(4,420,200000),
                                                       (7,320,220000),(5,640,300000),(7,520,360000)]):
        for target,rep in itertools.product(["net","net_r","hurdle","utility"],REPS):
            specs.append(dict(id=len(specs),rep=rep,target=target,depth=depth,iterations=iterations,
                              max_rows=max_rows,seed=1161+wave))
    return specs


def train(c,idx,spec):
    rng=np.random.default_rng(spec["seed"])
    # Equal number per scheduled opportunity; training draws cannot cross the date fold.
    per=min(len(INDEX),max(1,int(np.ceil(spec["max_rows"]/len(idx)))))
    rows=np.repeat(idx,per)
    # Without-replacement rotations give each action equal expected sampling probability at every origin.
    starts=rng.integers(0,len(INDEX),len(idx))
    offsets=rng.choice(len(INDEX),per,replace=False)
    actions=((starts[:,None]+offsets)%len(INDEX)).reshape(-1)
    y=series(c,rows,actions)
    good=np.isfinite(y[:,1]) & feasible(c,rows,actions)
    rows,actions,y=rows[good],actions[good],y[good]
    s,shape=INDEX[actions,:2].T
    risk=np.maximum(.5,.25*c.x[rows,s,shape,0])
    net=y[:,1]
    if spec["target"]=="hurdle":
        # E[positive cash] - E[negative cash]; no-fill contributes zero to both targets.
        value=np.column_stack([np.maximum(net,0),np.maximum(-net,0)])/risk[:,None]
    elif spec["target"]=="utility":
        value=(net-.15*np.nan_to_num(y[:,2])-.10*np.nan_to_num(y[:,3]))/risk
    elif spec["target"]=="net_r":value=net/risk
    else:value=net
    loss="MultiRMSE" if value.ndim==2 else "RMSE"
    m=CatBoostRegressor(depth=spec["depth"],iterations=spec["iterations"],learning_rate=.045,
                        l2_leaf_reg=12,loss_function=loss,verbose=False,allow_writing_files=False,
                        thread_count=2,random_seed=spec["seed"])
    # Each date of sampled, admissible counterfactuals has identical total fitting weight.
    _,inv,counts=np.unique(c.dates[rows],return_inverse=True,return_counts=True)
    weight=1/counts[inv]
    m.fit(matrix(c,rows,actions,spec["rep"]),value,sample_weight=weight/weight.mean())
    return m


def predict(c,idx,spec,model):
    result=np.full((len(idx),len(INDEX)),-np.inf,np.float32)
    for first in range(0,len(idx),384):
        batch=idx[first:first+384]
        rows=np.repeat(batch,len(INDEX));a=np.tile(np.arange(len(INDEX)),len(batch))
        allowed=feasible(c,rows,a)
        if not allowed.any():continue
        ix=np.flatnonzero(allowed)
        rr,aa=rows[ix],a[ix]
        values=model.predict(matrix(c,rr,aa,spec["rep"]),thread_count=1)
        if spec["target"]=="hurdle":
            values=np.maximum(0,values[:,0])-np.maximum(0,values[:,1])
        if spec["target"]!="net":
            ss,tt=INDEX[aa,:2].T
            values*=np.maximum(.5,.25*c.x[rr,ss,tt,0])
        result[first+ix//len(INDEX),aa]=np.round(values,7)
    return result


def actions(scores,margin):
    pick=scores.argmax(1)
    pick[scores.max(1)<=margin]=-1
    return pick


def ledger(c,idx,pick):
    y=c.y[idx,np.maximum(0,pick)].copy()
    idle=pick<0
    y[idle]=np.nan;y[idle,0]=4.;y[idle,1]=0.
    scale,tilt=INDEX[np.maximum(0,pick),:2].T
    risk=np.maximum(.5,.25*c.x[idx,scale,tilt,0])
    phase=((c.stamps[idx]//NS-900)//180)%4
    return pd.DataFrame(dict(date=c.dates[idx],stamp=c.stamps[idx],phase=phase,action=pick,net=y[:,1],
        mae=y[:,2],giveback=y[:,3],status=y[:,0],hold_s=y[:,4],side=y[:,5],
        filled=np.isfinite(y[:,7]),unknown=y[:,0]==2,strict=(y[:,1]>=.5*risk-1e-6)&(y[:,2]<=.75*risk+1e-6)&(y[:,3]<=risk+1e-6),
        favorable=(y[:,1]>1e-6)&(y[:,2]<=1.5*risk+1e-6)&(y[:,3]<=2*risk+1e-6)))


def summary(rows):
    return rows.assign(attempt=rows.action.ge(0),n=1).groupby(["date","phase"],as_index=False).agg(
        slots=("n","sum"),attempt=("attempt","sum"),fills=("filled","sum"),unknown=("unknown","sum"),
        net=("net","sum"),mae=("mae","sum"),giveback=("giveback","sum"),strict=("strict","sum"),favorable=("favorable","sum"))


def search(root,out,cutoff):
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(source=sha256(Path(__file__)),corpus=sha256(root/"complete.json"),folds=FOLDS,specs=candidates(),margins=MARGINS,
             clock_phases=4,cutoff=cutoff,score="mean source-day account-equivalent PnL minus one day SE, all opportunities equally weighted",
             primary="exclude negative controls; WAIT if score <=0; reserve comparison includes absolute PnL and same-activity controls")
    file=out/"protocol.json"
    if file.exists() and json.loads(file.read_text())!=json.loads(json.dumps(cfg)):
        raise ValueError("Study differs from frozen configuration")
    write_json(file,cfg)
    c=load(root,True)
    if max(c.dates)>="2026-03-01":raise ValueError("Out-of-period dates")
    for spec in candidates():
        dest=out/("trial_%03d.parquet"%spec["id"])
        if dest.exists():continue
        if pd.Timestamp.now(tz="UTC")>=pd.Timestamp(cutoff):break
        timer=time.perf_counter();days=[]
        for lo,hi in FOLDS:
            train_idx=np.flatnonzero(c.dates<lo);idx=np.flatnonzero((c.dates>=lo)&(c.dates<hi))
            with threadpool_limits(2):
                m=train(c,train_idx,spec)
                scores=predict(c,idx,spec,m)
            for margin in MARGINS:
                days.append(summary(ledger(c,idx,actions(scores,margin))).assign(margin=margin))
        temp=dest.with_suffix(".partial")
        pd.concat(days).to_parquet(temp,index=False);temp.replace(dest)
        print(spec["id"],spec["rep"],spec["target"],round(time.perf_counter()-timer,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--cutoff",default="2026-11-18T10:35:00Z")
    a=p.parse_args();search(a.root,a.out,a.cutoff)
