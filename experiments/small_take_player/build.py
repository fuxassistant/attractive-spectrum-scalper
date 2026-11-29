"""Compute executable shadow arms and two strictly timed snapshots per offered side."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .context import Context
from .engine import Path, UNKNOWN, execution, first_state, intervention, leg
from .inputs import NS, OUT, book, is_sep, offers


# (deadline seconds, stop, take, positive-state protection); prices in units of 0.05.
SPECS = {
    "tight60":(60,20,20,0), "tight":(300,20,20,0),
    "wide60":(60,80,20,0), "small":(300,80,20,0), "tiny":(300,80,12,0),
    "large":(300,80,160,0), "floor":(300,80,160,1), "trail":(300,80,160,2),
}
SPECIAL = ("close","flip","add")
EMPTY = Path(0,UNKNOWN,-1,-1,0,0,0,-1,0)


def paths(ctx,offer,relative,want_depth):
    side=int(relative*offer.side)
    signal=int(offer.signal_ns)
    entry=int(offer.entry_ns)
    deadline=entry+300*NS
    book_t=ctx.arrays
    t,b,a,b2,a2,seg=book_t
    j=t.searchsorted(signal,"right")-1
    signal_ok=j>=0 and seg[j]>=0 and signal-t[j]<=NS
    e=execution(t,seg,seg[j],entry) if signal_ok else -1
    base=dict(id=offer.id,day=offer.day,symbol=offer.symbol,signal_ns=signal,entry_ns=entry,
              side=side,relative=relative,scale=offer.scale,family3=int(offer.family=="trend3"),
              priority=offer.priority,signal_ok=signal_ok)
    entry_x=dict(base,clock=signal)
    if signal_ok:
        entry_x.update(ctx.snapshot(signal,side))
    state_x=None
    arms={name:EMPTY for name in (*SPECS,*SPECIAL)}
    direction=0
    state_ns=-1
    if e>=0:
        paid=int(a[e] if side>0 else b[e])
        for name,(seconds,stop,take,mode) in SPECS.items():
            arms[name]=leg(*book_t,entry,entry+seconds*NS,side,1,paid,0,stop,take,mode)
        direction,state_ns,low,high=first_state(t,b,a,seg,entry,deadline,side,paid)
        if direction:
            i=t.searchsorted(state_ns,"right")-1
            state_x=dict(base,clock=state_ns,elapsed=(state_ns-entry)/NS,
                         mark=side*((b[i] if side==1 else a[i])-paid)/20,
                         low=low/20,high=high/20,stage=direction,**ctx.snapshot(state_ns,side))
        for act,name in enumerate(SPECIAL):
            if act==2 and not want_depth:
                continue
            arms[name]=(intervention(*book_t,entry,deadline,side,paid,state_ns,arms["small"],act)
                        if direction==-1 else arms["small"])
    y=dict(id=offer.id,relative=relative,stage=direction,state_ns=state_ns)
    for name,r in arms.items():
        for key in ("cash","end","reason","low","high","dd","arm","changed","trigger"):
            value=getattr(r,key)
            if key in ("cash","low","high","dd"):
                value=value/20 if r.reason!=UNKNOWN else np.nan
            y[f"{name}_{key}"]=value
    return entry_x,state_x,y


def one(job,save=True):
    day,group=job
    folder=OUT/"days"
    if save and (folder/(day+"_paths.parquet")).exists():
        return day
    assert group.symbol.nunique()==1
    q=book(day)
    ctx=Context(day,group.symbol.iat[0],q)
    entries,states,outcomes=[],[],[]
    for offer in group.itertuples(index=False):
        for relative in (1,-1):
            x,s,y=paths(ctx,offer,relative,is_sep(day))
            entries.append(x)
            if s is not None:
                states.append(s)
            outcomes.append(y)
    frames=[pd.DataFrame(l) for l in (entries,states,outcomes)]
    if not save:
        return frames
    for name,frame in zip(("entries","states","paths"),frames):
        dest=folder/(day+"_"+name+".parquet")
        tmp=dest.with_suffix(".partial")
        frame.to_parquet(tmp,index=False,compression="zstd")
        tmp.replace(dest)
    return day


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--dates",nargs="+")
    args=parser.parse_args()
    f=offers()
    if args.dates:
        f=f[f.day.isin(args.dates)]
    (OUT/"days").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for i,day in enumerate(pool.map(one,f.groupby("day"))):
            if i%10==0 or is_sep(day):
                print(i+1,day,flush=True)
