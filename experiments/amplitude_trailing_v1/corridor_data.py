"""Joint level-life and action oracle with causal channel construction and two-sided OCO."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

from experiments.amplitude_oracle_v1 import episodes, kernel as base
from experiments.amplitude_oracle_v1.run import sha256
from . import corridor_state as state, kernel as exits
from .build import write_json

HERE=Path(__file__).parent
SCALES=[180,360,540]
NS=1_000_000_000
# zone inset, reclaim distance, target, stop, maximum hold, activation R, trail width R, grace, extra adverse USD
TACTICS=np.array([
    [.10,0,.50,.10,180,-1,0,0,0],[.10,.12,.50,.10,540,-1,0,0,0],
    [.25,.12,.85,.25,360,-1,0,0,0],[.10,.12,.85,.10,540,-1,0,5,.50],
    [.10,0,1.25,.25,540,.75,.75,0,0],[.25,0,.85,.10,360,.5,.5,0,0],
    [.10,.12,1.25,.10,540,.75,1.,0,0],[.25,.12,.50,.25,180,-1,0,3,.50],
], dtype="float64")
METRICS=["status","net","mae","giveback","hold_s","side","reason","entry_offset_ms"]


@njit(cache=True)
def snap(v):
    return np.round(np.rint(v/.1)*.1,8)


@njit(cache=True)
def play(t,bid,ask,origin,mid,low,high,lat,fee,tactics):
    # [near edge, other edge, both simultaneously]; choose earliest trigger before observing exits.
    result=np.full((len(tactics),3,8),np.nan)
    width=high-low
    risk=max(.50,.25*width)
    near=0 if mid<=(low+high)*.5 else 1
    anchor=np.searchsorted(t,origin,side="right")-1
    for k in range(len(tactics)):
        zone,confirm,target,stop,hold,activation,trail,grace,extra=tactics[k]
        positive=np.full((2,8),np.nan)
        for j in range(2):
            side=1 if j==0 else -1
            edge=low if side==1 else high
            sl=snap(edge-side*stop*width)
            sl=round(min(sl,snap(edge)-.1) if side==1 else max(sl,snap(edge)+.1),8)
            tp=snap(edge+side*target*width)
            params=np.array([float(side),snap(edge+side*zone*width),max(.1,snap(confirm*width)) if confirm else 0.,
                             tp,sl,hold,grace,extra])
            st,why,ix,stamp=base._entry(t,bid,ask,anchor,origin,params,90*NS,lat,5*NS)
            row=positive[j]
            row[0]=st
            row[5]=side
            row[6]=why
            if st!=1:
                row[1]=0. if st!=2 else np.nan
                continue
            r=np.full(16,np.nan)
            paid=ask[ix] if side==1 else bid[ix]
            if activation<0:
                base._position(t,bid,ask,ix,stamp,origin,params,lat,fee,5*NS,r)
            else:
                variant=np.array([grace,extra,activation,trail,np.nan,0.])
                exits._simulate(t,bid,ask,ix,origin,stamp,side,paid,tp,sl,int(hold*NS),
                                risk,variant,lat,fee,5*NS,.1,r)
            row[0],row[1],row[2],row[3],row[4],row[6]=r[0],r[3],r[4],r[6],r[2],r[11]
            row[7]=(stamp-origin)/1e6
        result[k,0]=positive[near]
        result[k,1]=positive[1-near]
        ta,tb=positive[0,7],positive[1,7]
        if np.isfinite(ta) and (not np.isfinite(tb) or ta<tb):
            result[k,2]=positive[0]
        elif np.isfinite(tb) and (not np.isfinite(ta) or tb<ta):
            result[k,2]=positive[1]
        elif np.isfinite(ta) or (positive[0,0]!=2 and positive[1,0]!=2):
            result[k,2,0]=0
            result[k,2,1]=0
            result[k,2,6]=20 if np.isfinite(ta) else 0
        else:
            result[k,2,0]=2
    return result


def make(date,latency=100,fee=.30):
    day=episodes.load_native(date)
    origins=episodes.make_origins(day,scales_s=tuple(SCALES),stride_s=180,start_utc="00:15",end_utc="20:15")
    stamps=origins.drop_duplicates("decision_ns").decision_ns.to_numpy()
    label=np.full((len(stamps),3,2,len(TACTICS),3,len(METRICS)),np.nan,dtype=np.float32)
    label[...,0]=4  # proposal unavailable: observable cash if selected
    label[...,1]=0
    dayzero=pd.Timestamp(date,tz="UTC").value
    grid=dayzero+np.arange(20*3600+16*60,dtype=np.int64)*NS
    idx=(np.searchsorted(day.t_ns,grid,side="right")-1).clip(0)
    mid=(day.bid[idx]+day.ask[idx])*.5
    ends=np.r_[np.flatnonzero(day.segment[1:]!=day.segment[:-1])+1,len(day.t_ns)]
    obs=np.full((len(stamps),3,2,len(state.FEATURES)),np.nan,dtype=np.float32)
    edges=np.full((len(stamps),3,2,2),np.nan,dtype=np.float64)
    for n,o in enumerate(origins.itertuples(index=False)):
        if not o.eligible:
            continue
        g,si=divmod(n,3)
        if stamps[g]!=o.decision_ns or SCALES[si]!=o.scale_s:
            raise ValueError("Changed origin ordering")
        second=(o.decision_ns-dayzero)//NS
        prefix=mid[second-o.scale_s:second+1]
        start=o.quote_index
        end=min(ends[np.searchsorted(ends,start,side="right")],
                np.searchsorted(day.t_ns,o.decision_ns+640*NS,side="right"))
        for tilt in range(2):
            lo,hi,x=state.features(prefix,o.spread,tilt==1)
            if not np.isfinite(x[0]):
                continue
            obs[g,si,tilt]=x
            edges[g,si,tilt]=[lo,hi]
            label[g,si,tilt]=play(day.t_ns[start:end],day.bid[start:end],day.ask[start:end],o.decision_ns,
                                  o.mid,lo,hi,int(latency*1e6),fee,TACTICS)
    return dict(time=stamps,x=obs,edges=edges,y=label)


def one(task):
    date,out,latency,fee=task
    dest=out/(date+".npz")
    if dest.exists():return
    arrays=make(date,latency,fee)
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,**arrays)
    dest.with_suffix(".partial").replace(dest)


def build(out,jobs,latency,fee,period):
    dates=episodes.development_days()
    dates=[d for d in dates if d>="2025-10-01" and (d<"2026-03-01" if period=="train" else d>="2026-03-01")]
    if not dates or dates[-1]>="2026-05-01":
        raise ValueError("Unexpected dates")
    out.mkdir(parents=True,exist_ok=True)
    spec={"dates":dates,"latency":latency,"fee":fee,"scales":SCALES,"tactics":TACTICS.tolist(),
          "metrics":METRICS,"features":state.FEATURES,"source":[sha256(f) for f in
                [Path(__file__),Path(state.__file__),HERE/"corridor_protocol.json",Path(exits.__file__),Path(base.__file__)]]}
    protocol=out/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())!=spec:
        raise ValueError("Corpus settings changed")
    write_json(protocol,spec)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,_ in enumerate(pool.map(one,[(d,out,latency,fee) for d in dates])):
            if (i+1)%10==0:print("completed",i+1,"/",len(dates),flush=True)
    write_json(out/"complete.json",{d:sha256(out/(d+".npz")) for d in dates})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--latency",type=int,default=100);p.add_argument("--fee",type=float,default=.30)
    p.add_argument("--period",choices=["train","test"],default="train")
    a=p.parse_args();build(a.out,a.jobs,a.latency,a.fee,a.period)
