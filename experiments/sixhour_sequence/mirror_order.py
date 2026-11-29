"""Resolve physical order when fill latency ties the two actions or one exit is missing."""
import numpy as np
import pandas as pd
from numba import njit
from .dataset import OUT
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at


@njit(nogil=True)
def first(data,start,end,center,mirror):
    raw,t,b,a,seg=data
    at=index_at(raw,t,seg,start)
    if at<0:return -1
    last=index_at(raw,t,seg,end-1)
    for j in range(at,np.searchsorted(t,end,"left")):
        if seg[j]!=seg[at]:return -1
        mid=(a[j]+b[j])/20
        x=abs(mid-center)<=.5+1e-8
        y=abs(mid-mirror)<=.5+1e-8
        if x and y:return 3
        if x:return 0
        if y:return 1
    return 2 if last>=at and seg[last]==seg[at] else -1


def run():
    f=pd.read_parquet(OUT/"mirror_paths.parquet")
    codes={0:"toward",1:"away",2:"neither",3:"tie",-1:"unknown"}
    audit_days=np.random.default_rng(43143).choice(f.day.unique(),12,replace=False)
    focus=f[f.first_touch.isin(["unknown","tie"])|f.day.isin(audit_days)]
    value=f.set_index("id").first_touch.copy()
    for day,g in focus.groupby("day"):
        data=tape(day)
        for r in g.itertuples():
            state=codes[first(data,r.signal,r.deadline,r.center,r.mirror_center)]
            if r.first_touch not in ["unknown","tie"]:assert state==r.first_touch
            value.loc[r.id]=state
    value.rename("physical_first").to_frame().reset_index().to_parquet(OUT/"mirror_first.parquet",index=False)
    print("checked",len(focus),"from",len(f),"physical counts",value.value_counts().to_dict())


if __name__=="__main__":run()
