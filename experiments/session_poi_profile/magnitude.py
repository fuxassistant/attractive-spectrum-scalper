"""Executable path magnitudes and distance reached before the next visit."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at, LAT
from .build import MIN, OUT


@njit(cache=True,nogil=True)
def excursion(data,start,deadline,side,center):
    raw,t,b,a,seg=data
    i=index_at(raw,t,seg,start)
    j=index_at(raw,t,seg,deadline-1)
    zmax=0.
    for k in range(i,np.searchsorted(t,deadline,"left")):
        if seg[k]!=seg[i]:
            return zmax,-1
        z=side*((b[k]+a[k])/20.-center)
        if z<-.5-1e-8: return zmax,-1
        if z<=.5+1e-8: return zmax,1
        zmax=max(z,zmax)
    return zmax,0 if j>=i and seg[j]==seg[i] else -1


def room_day(g):
    data=tape(g.day.iloc[0])
    raw,t,b,a,seg=data
    rows=[]
    for r in g.itertuples():
        row=dict(id=r.id)
        if r.stage=="leave":
            maximum,finished=excursion(data,r.ns,r.deadline,r.side,r.center)
            row.update(extra_depth=maximum,returned=finished,
                depth4=1. if maximum>=4.-1e-8 else (0. if finished>=0 else np.nan))
        entry=r.ns+LAT
        i=index_at(raw,t,seg,entry); ref=index_at(raw,t,seg,r.ns)
        if min(i,ref)>=0 and seg[i]==seg[ref]:
            for horizon in (5,15,30,60,0):
                end=r.ns+horizon*MIN if horizon else r.deadline
                if end>r.deadline: continue
                j=index_at(raw,t,seg,end-1)
                if j<i or seg[i]!=seg[j]: continue
                long=(b[i:j+1].max()-a[i])/10.
                short=(b[i]-a[i:j+1].min())/10.
                fade,push=(short,long) if r.side==1 else (long,short)
                row["room"+str(horizon)]=max(fade,push)
                row["fade_room"+str(horizon)]=fade
                row["push_room"+str(horizon)]=push
                row["edge"+str(horizon)]=fade-push
        rows.append(row)
    return rows


def run():
    f=pd.read_parquet(OUT/"episodes.parquet")
    with ThreadPoolExecutor(3) as pool:
        rows=[v for g in pool.map(room_day,(g for _,g in f.groupby("day"))) for v in g]
    pd.DataFrame(rows).to_parquet(OUT/"magnitudes.parquet",index=False)


if __name__=="__main__":
    run()
