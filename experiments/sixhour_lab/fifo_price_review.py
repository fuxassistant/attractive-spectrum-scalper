"""Reconsider an outstanding limit when the post-fill quote first moves a dollar or two from its own anchor."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numba import njit
from threadpoolctl import threadpool_limits

from .fifo_first_fill import ROOT, OUT, LAT, tape, index_at, observe, forecasts, evaluate


@njit
def crossing(raw,t,b,a,seg,start,stop,size):
    i=index_at(raw,t,seg,start)
    if i<0:
        return -1
    anchor=b[i]+a[i]
    limit=np.searchsorted(t,stop,"left")
    for j in range(i+1,limit):
        if seg[j]!=seg[i]:
            return -1
        if abs(b[j]+a[j]-anchor)>=20*size:
            return t[j]
    return 0


def review(data,r,size):
    terminal=r.endX
    record=dict(active=False,decision=r.entry+LAT,close_cash=r.pnlX,close_end=terminal,reason="no_brick")
    if r.status<0 or r.entry<0 or r.side==0:
        return record
    start=int(r.entry)+LAT
    stop=min(r.expiry,r.exit) if r.status==2 else r.expiry
    if start>=stop:
        return record
    trigger=crossing(*data,start,stop,size)
    if trigger<0:
        return dict(record,active=True,close_cash=np.nan,close_end=-1,reason="unknown_path")
    if trigger==0:
        return record
    return observe(data,r,trigger-start)


def sample(path):
    rows=pd.read_parquet(path).query("stage=='touch' and horizon=='landmark'")
    if rows.empty:
        return pd.DataFrame()
    data=tape(rows.day.iloc[0])
    # A decision timestamp uses the last update with that receive time throughout the replay.
    raw,t,b,a,seg=data
    keep=np.r_[np.diff(t)!=0,True]
    data=raw,t[keep],b[keep],a[keep],seg[keep]
    pieces=[]
    for size in (1,2):
        states=[review(data,r,size) for r in rows.itertuples()]
        pieces.append(rows.join(pd.DataFrame(states,index=rows.index)).assign(size_usd=size))
    return pd.concat(pieces,ignore_index=True)


def run():
    paths=sorted((ROOT/"sixhour_sequence/range_fifo_days").glob("*_pairs.parquet"))
    with ThreadPoolExecutor(3) as pool:
        frame=pd.concat(pool.map(sample,paths),ignore_index=True)
    summaries=[]
    for size,raw in frame.groupby("size_usd"):
        folder=OUT/("brick_"+str(size))
        folder.mkdir(parents=True,exist_ok=True)
        with threadpool_limits(limits=1):
            f=forecasts(raw.copy())
        f.to_parquet(folder/"states.parquet",index=False)
        evaluate(f,folder)
        summaries.append(pd.read_csv(folder/"scores.csv").assign(size_usd=size))
    pd.concat(summaries,ignore_index=True).to_csv(OUT/"brick_comparison.csv",index=False)


if __name__=="__main__":
    run()
