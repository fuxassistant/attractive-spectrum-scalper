"""Time-integrated executable P&L channels for follow/invert. Future targets only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0,str(LAB/"gc_renko100_20261123/data"))
import build as archive

NS = 10**9
HORIZONS = ["base","5","15","30"]
CHANNELS = ["follow_gain","follow_loss","invert_gain","invert_loss",
            "mark_follow","mark_invert"]


@njit(cache=True)
def shape(x):
    return min(x,6.) * min(x,1.)


@njit(cache=True)
def trace(clock, bid, ask, entry, baseline_exit, side):
    horizons = np.array([baseline_exit,entry+300*NS,entry+900*NS,entry+1800*NS],dtype=np.int64)
    out = np.full((4,6),np.nan)
    if entry<clock[0] or entry>clock[-1]:
        return out
    idx = np.searchsorted(clock,entry,side="right")-1
    paid_long, paid_short = ask[idx],bid[idx]
    active_time = entry
    areas = np.zeros(4)
    for h in np.argsort(horizons):
        end = horizons[h]
        if end<=entry or end>clock[-1]:
            continue
        while active_time<end:
            forward = (bid[idx]-paid_long)/NS
            reverse = (paid_short-ask[idx])/NS
            if side<0:
                forward,reverse = reverse,forward
            until = end if idx+1==len(clock) else min(clock[idx+1],end)
            weight = (until-active_time)/NS
            areas[0] += weight*shape(max(forward,0.))
            areas[1] += weight*shape(max(-forward,0.))
            areas[2] += weight*shape(max(reverse,0.))
            areas[3] += weight*shape(max(-reverse,0.))
            active_time=until
            if idx+1<len(clock) and clock[idx+1]==until:
                idx+=1
        for c in range(4):
            out[h,c]=areas[c]*NS/(end-entry)
        f,r=(bid[idx]-paid_long)/NS,(paid_short-ask[idx])/NS
        out[h,4]=f if side>0 else r
        out[h,5]=r if side>0 else f
    return out


def daily(chunk, catalog):
    day,rows=chunk
    low,high=archive.session_hours.session_bounds_ns(day)
    values=[]
    for utc,group in rows.groupby("utc_date"):
        table=pq.read_table(Path(catalog[utc][0]["market"])/"quotes.parquet",columns=archive.QCOL,
                   filters=[("available_ns",">=",low),("available_ns","<",high)])
        source={c:table[c].to_numpy() for c in archive.QCOL}
        unique=np.r_[np.diff(source["available_ns"])!=0,True]
        source={c:v[unique] for c,v in source.items()}
        groups={source["available_ns"][l]:(l,r) for l,r in archive.runs(source)}
        for start, batch in group.groupby("segment_start"):
            l,r=groups[start]
            t,b,a=[source[c][l:r] for c in ["available_ns","bid_nano","ask_nano"]]
            changed=np.r_[True,(np.diff(b)!=0)|(np.diff(a)!=0)]
            changed[-1]=True
            t,b,a=t[changed],b[changed],a[changed]
            for row in batch.itertuples():
                matrix=trace(t,b,a,row.entry_ns,row.exit_ns,row.side)
                values.append([row.origin_id,*matrix.ravel()])
    return values


def main():
    origins=pd.read_parquet(LAB/"gc_session_trend_20261124/data/opportunities.parquet")
    origins=origins[origins.fixed_slot].sort_values("origin_id")
    cat=archive.replay.source_catalog()
    rows=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,result in enumerate(pool.map(lambda g:daily(g,cat),origins.groupby("date"))):
            rows.extend(result)
            if i%50==0: print(i+1,len(rows),flush=True)
    names=[c+"_"+h for h in HORIZONS for c in CHANNELS]
    output=pd.DataFrame(rows,columns=["origin_id",*names]).sort_values("origin_id")
    np.testing.assert_array_equal(output.origin_id,origins.origin_id)
    np.testing.assert_allclose(output.mark_follow_base,origins.follow,equal_nan=True)
    inverse=np.where(origins.side.eq(1),origins.short,origins.long)
    np.testing.assert_allclose(output.mark_invert_base,inverse,equal_nan=True)
    for h in HORIZONS:
        a=output[[c+"_"+h for c in CHANNELS[:4]]].dropna()
        assert len(a)>0 and a.min().min()>=0 and a.max().max()<=6+1e-7
        assert (a.iloc[:,0]+a.iloc[:,1]).max()<=6+1e-7
    dest=HERE/"areas.parquet"
    tmp=dest.with_suffix(".parquet.tmp")
    output.to_parquet(tmp,index=False)
    tmp.replace(dest)
    (HERE/"teacher_verification.json").write_text(json.dumps(dict(n=len(output),
        known={h:int(output["mark_follow_"+h].notna().sum()) for h in HORIZONS},
        original_and_inverse_cash_equal=True,units="USD/oz scaled time mean; quadratic below one, saturated at six"),indent=2))
    print("verified",len(output),flush=True)


if __name__=="__main__": main()
