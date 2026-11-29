"""Read a causal absolute-price memory at true, shifted and older corridor walls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from experiments.price_level_memory_v1 import memory
from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from .build import write_json

FIELDS=["log_dwell_seconds","log_arrivals","log_restarts","upward_rejection_share","downward_rejection_share",
        "log_jumps","log_unresolved","active_visit","log_observed_age_s","age_known","coverage"]
PLACES=["true_now","outward_2usd","inward_2usd","true_15min_older"]


def summarize(v,coverage):
    return np.stack([np.log1p(v[...,0]),np.log1p(v[...,3]),np.log1p(v[...,4]),
                     (v[...,7]+.5)/(v[...,6]+v[...,7]+1),(v[...,8]+.5)/(v[...,5]+v[...,8]+1),
                     np.log1p(v[...,9]),np.log1p(v[...,10]),v[...,11],np.log1p(v[...,12]),v[...,13],
                     np.broadcast_to(coverage,v[...,0].shape)],axis=-1)


def snapshots(native,queries,edges):
    t=native.t_ns
    # F_LAST same-time duplicates expose only the last book to a decision at that time.
    take=np.r_[np.flatnonzero(t[1:]!=t[:-1]),len(t)-1]
    bid=np.rint(native.bid[take]*1e9).astype(np.int64)
    ask=np.rint(native.ask[take]*1e9).astype(np.int64)
    good=native.segment[take]>=0
    step=500000000
    begin=int(bid[good].min()//step)-1
    end=int(ask[good].max()//step)+1
    clocks=np.unique(np.r_[queries,queries-900*episodes.NS])
    clocks=clocks[clocks>=t[take[0]]]
    out=np.full((*edges.shape,4,len(FIELDS)),np.nan,dtype=np.float32)
    if not len(clocks):
        return out
    data,stats=memory._snapshots(t[take],bid,ask,good,native.epoch[take],clocks,begin,end-begin+1,step,
                                 200000000,5*episodes.NS)
    for i,(q,edge) in enumerate(zip(queries,edges)):
        for p,(offset,shift) in enumerate([(0,0),(0,2),(0,-2),(900,0)]):
            tm=q-offset*episodes.NS
            if tm<clocks[0]:continue
            ix=np.searchsorted(clocks,tm)
            prices=edge+np.array([-shift,shift])
            valid=np.isfinite(prices)
            inds=np.rint(np.nan_to_num(prices)*1e9).astype("int64")//step-begin
            within=valid&(inds>=0)&(inds<data.shape[1])
            v=np.zeros((*edge.shape,len(memory.FIELDS)))
            v[...,12]=np.nan
            v[within]=data[ix,inds[within]]
            coverage=stats[ix,0]/max(1.,stats[ix,1])
            out[i,...,p,:]=np.where(valid[...,None],summarize(v,coverage),np.nan)
    return out


def one(task):
    corp,out,date=task
    dest=out/(date+".npz")
    if dest.exists():return
    with np.load(corp/(date+".npz")) as f:
        t,edges=f["time"],f["edges"]
    raw=episodes.load_native(date)
    values=snapshots(raw,t,edges)
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,time=t,place=values)
    dest.with_suffix(".partial").replace(dest)


def build(corp,out,jobs):
    dates=sorted(json.loads((corp/"complete.json").read_text()))
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(dates=dates,corpus=sha256(corp/"complete.json"),src=sha256(Path(__file__)),
             original=sha256(Path(memory.__file__)),features=FIELDS,places=PLACES,
             bin_usd=.50,hysteresis_usd=.20,gap_s=5,carry="current admitted trading day only")
    spec=out/"protocol.json"
    if spec.exists() and json.loads(spec.read_text())!=cfg:raise ValueError("Incompatible price-place table")
    write_json(spec,cfg)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,_ in enumerate(pool.map(one,[(corp,out,d) for d in dates])):
            if (i+1)%10==0:print("completed",i+1,"/",len(dates),flush=True)
    write_json(out/"complete.json",{d:sha256(out/(d+".npz")) for d in dates})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("corp",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--jobs",type=int,default=1)
    a=p.parse_args();build(a.corp,a.out,a.jobs)
