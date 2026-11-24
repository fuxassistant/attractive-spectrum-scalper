"""Prospective event-triggered starts. Earlier observations are mapped to the newly visible levels."""
import numpy as np
import pandas as pd
from . import context,engine
from .engine import OUT,SPAN,SECOND


def run():
    rows=[]
    for root,split in [(context.ROOT,"aug"),(OUT/"feb_days","feb")]:
        for path in sorted(root.iterdir()):
            if not (path/"fast.parquet").exists(): continue
            d=context.load_day(path.resolve())
            t=d["t_ns"]
            mid=d["mid"]
            quote=d["quote_valid"]
            restart=np.r_[True,~quote[1:] | ~quote[:-1] | (t[1:]-t[:-1]!=SECOND) | (d["epoch"][1:]!=d["epoch"][:-1])]
            after_reset=np.arange(len(t))-np.maximum.accumulate(np.where(restart,np.arange(len(t)),0))
            for crossings in (0,1,2):
                free=0
                for i in np.flatnonzero(d["inside"] & (after_reset>=90) & (t//SECOND%5==0)):
                    if t[i]<free or t[i]//(86400*SECOND)!=(pd.Timestamp(path.name,tz="UTC").value//(86400*SECOND)):continue
                    lo,hi=d["B"][i],d["C"][i]
                    width=hi-lo
                    p=(mid[i]-lo)/width
                    side=1 if p<=.22 else (-1 if p>=.78 else 0)
                    if not side:continue
                    spread=d["ask"][i]-d["bid"][i]
                    # A return to the centre at the current spread must pay roundtrip plus one tick.
                    if side*((lo+hi)/2-mid[i])-spread < engine.FEE+.10:continue
                    hist=(mid[i-90:i+1]-lo)/width
                    if np.mean((hist>=-.12)&(hist<=1.12))<.8:continue
                    bins=np.where(hist<=.2,1,np.where(hist>=.8,-1,0))
                    hits=bins[bins!=0]
                    if len(hits)<2 or (hits[:-1]!=hits[1:]).sum()<crossings: continue
                    free=t[i]+SPAN*SECOND
                    last=t.searchsorted(free)
                    offsets=((t[i:last]-t[i])//SECOND).astype(int)
                    good=np.zeros(SPAN,bool)
                    good[offsets]=quote[i:last] & (d["epoch"][i:last]==d["epoch"][i])
                    arr=[]
                    for k in ("bid","ask","mid"):
                        v=np.full(SPAN,np.nan)
                        v[offsets]=d[k][i:last]
                        arr.append(v)
                    shape=engine.structure(arr[2],good,lo,hi)[0]
                    for rule in (engine.RULES[2],engine.RULES[3],engine.RULES[4]):
                        legs,u=engine.simulate(*arr,good,lo,hi,rule.band,rule.confirmation,rule.exit_fraction,
                            rule.stop_buffer,rule.hold_s,rule.flip,rule.lock)
                        rows.append(dict(date=path.name,birth_ns=t[i]+SECOND,prior_crossings=crossings,
                           rule=rule.name,activity=shape,filled=len(legs),unknown=u,net=np.nan if u else sum(l[8] for l in legs)))
    d=pd.DataFrame(rows)
    d.to_parquet(OUT/"event_starts.parquet",index=False)
    d["period"]=np.select([d.date<"2026-03",d.date<"2026-08-26",d.date=="2026-08-26"],["feb","fit","cal"],default="aug_test")
    d.groupby(["period","prior_crossings","rule"]).agg(games=("net","size"),known_legs=("filled","sum"),
       unknown=("unknown","sum"),net=("net","sum"),shape_known=("activity","count"),shape_hits=("activity","sum")).to_csv(OUT/"event_starts.csv")

if __name__=="__main__": run()
