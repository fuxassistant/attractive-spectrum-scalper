"""Reprice the same decision clocks after waiting for bar release, at 1/2-oz depth."""
import argparse
import json

import numpy as np
import pandas as pd

from ..spot_native import DEST as NATIVE,materialize
from .market import DEST,WEEKS,flat,packets
from .ohlc_sides import MS,snapshot


OUT=DEST/"close_wait"
WAITS=(0,350,750,1000,3000)


def make_grid():
    OUT.mkdir(exist_ok=True,parents=True)
    sides=pd.read_parquet(DEST/"ohlc_sides/clocks.parquet")
    frames=[]
    prior_records=[]
    for (week,day),d in sides.groupby(["week","day"]):
        bk,depth,_=materialize(NATIVE/week,day)
        _,ts,b,a,seg=bk
        b=b/10.;a=a/10.
        t=d.available_ms.to_numpy()*MS
        at,known,_,_=snapshot(ts,b,a,seg,t)
        stop=ts.searchsorted(t+3000*MS,"right")
        starts=ts.searchsorted(t-3000*MS,"right")-1
        match=np.full(len(d),-1,np.int64)
        past=np.full(len(d),-1,np.int64)
        complete=np.zeros(len(d),bool)
        close=d.previous_close.to_numpy()
        for i in np.flatnonzero(known):
            begin=starts[i]
            if begin>=0 and t[i]-3000*MS-ts[begin]<=15_000*MS and seg[begin]==seg[at[i]]:
                complete[i]=True
                prefix=slice(begin,at[i]+1)
                earlier=np.flatnonzero((np.abs(b[prefix]-close[i])<=1e-7)&(seg[prefix]==seg[at[i]]))
                if len(earlier):
                    past[i]=ts[begin+earlier[-1]]
            if abs(b[at[i]]-close[i])<=1e-7:
                match[i]=t[i]
            else:
                sl=slice(at[i]+1,stop[i])
                ok=np.flatnonzero((np.abs(b[sl]-close[i])<=1e-7)&(seg[sl]==seg[at[i]]))
                if len(ok):
                    match[i]=ts[at[i]+1+ok[0]]
        prior_records.append(pd.DataFrame(dict(week=week,day=day,available_ms=d.available_ms,at_known=known,
            prior_window_known=complete,prior_price_observed=past>=0,present_equals_close=(match==t),
            match_at_or_after=match>=0,wait_ms=np.where(match>=0,(match-t)/MS,np.nan))))
        sends={f"fixed_{delay}":t+delay*MS for delay in WAITS}
        sends["first_match"]=match
        sends["match_or_timeout"]=np.where(match>=0,match,t+3000*MS)
        for rule,send in sends.items():
            fill=send+100*MS
            loc,seen,bid,ask=snapshot(ts,b,a,seg,fill)
            valid=known&(send>=0)&seen&(seg[loc]==seg[at])
            f=d[["day","week","available_ms"]].copy()
            f["wait_rule"]=rule
            f["matched"]=match>=0
            f["delay_ms"]=np.where(send>=0,(send-t)/MS,np.nan)
            f["fill_source_ns"]=pd.array([int(v) if k else None for v,k in zip(ts[loc],valid)],dtype="Int64")
            f["bid"]=np.where(valid,bid,np.nan)
            f["ask"]=np.where(valid,ask,np.nan)
            f["one_bid"]=np.where(valid,depth[loc,0],np.nan)
            f["one_ask"]=np.where(valid,depth[loc,1],np.nan)
            frames.append(f)
    grid=pd.concat(frames,ignore_index=True)
    original=pd.read_parquet(DEST/"schedule.parquet")
    p=grid[grid.wait_rule.eq("fixed_0")].merge(original,on=["week","day","available_ms"],validate="one_to_one")
    assert (p.fill_source_ns_x.fillna(-1)==p.fill_source_ns_y.where(p.decision_segment==p.fill_segment).fillna(-1)).all()
    before=p.decision_segment==p.fill_segment
    for key in ("bid","ask","one_bid","one_ask"):
        np.testing.assert_allclose(p[key],p["fill_"+key].where(before),atol=1e-7,rtol=0,equal_nan=True)
    dest=OUT/"latency_grid.parquet"
    if dest.exists():
        pd.testing.assert_frame_equal(grid,pd.read_parquet(dest))
    else:
        grid.to_parquet(dest,index=False,compression="zstd")
    pd.concat(prior_records,ignore_index=True).to_parquet(OUT/"close_availability.parquet",index=False,compression="zstd")


def recover(week):
    grid=pd.read_parquet(OUT/"latency_grid.parquet",filters=[("week","=",week)])
    snap=np.sort(grid.fill_source_ns.dropna().unique().astype(np.int64))
    d=(packets if week=="2026-08-10" else flat)(week,snap)
    assert set(snap)==set(d.source_ns) and d.source_ns.is_unique
    x=grid.dropna(subset=["fill_source_ns"]).merge(d,left_on="fill_source_ns",right_on="source_ns",validate="many_to_one",suffixes=("","_raw"))
    for k in ("bid","ask","one_bid","one_ask"):
        np.testing.assert_allclose(x[k],x[k+"_raw"],rtol=0,atol=1e-7,equal_nan=True)
    original=pd.read_parquet(DEST/(week+"_depth.parquet"))
    p=original.merge(d,on="source_ns",validate="one_to_one",suffixes=("","_rebuilt"))
    for k in ("two_bid","two_ask"):
        np.testing.assert_allclose(p[k],p[k+"_rebuilt"],rtol=0,atol=1e-7,equal_nan=True)
    d.to_parquet(OUT/(week+"_depth.parquet"),index=False,compression="zstd")
    (OUT/(week+"_receipt.json")).write_text(json.dumps(dict(week=week,requests=len(grid),raw_depth_states=len(snap),
        checked_native_sides=len(x),baseline_depth_overlap=len(p))))
    print(week,len(snap),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["grid","flat","packets"])
    which=parser.parse_args().mode
    if which=="grid":
        make_grid()
    else:
        for w in WEEKS:
            if (w=="2026-08-10")==(which=="packets") and not (OUT/(w+"_receipt.json")).exists():recover(w)
