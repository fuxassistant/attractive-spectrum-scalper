"""Native signed price-change labels and taker marks at fixed micro-horizons."""
import argparse
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,NS
from .features import OUT
from .organizer import DEST

MICRO=OUT/"micro"
HORIZONS=np.array([1,5,30,120],dtype="int64")


@njit(nogil=True)
def one(raw,t,b,a,seg,now,side,end,unit):
    # b and a are native tenths of USD, midpoint uses half ticks.
    i=index_at(raw,t,seg,now)
    first=index_at(raw,t,seg,now+NS//10)
    entry_same=i>=0 and first>=0 and seg[i]==seg[first]
    values=np.full((4,8),np.nan)
    pace=np.nan
    if i<0: return values,pace
    startmid=(a[i]+b[i])/20.
    continuous=index_at(raw,t,seg,end)
    if continuous>=0 and seg[i]==seg[continuous]:
        pace=(end-now)/NS
    for j in range(4):
        target=now+HORIZONS[j]*NS
        mark=index_at(raw,t,seg,target)
        if mark<i or seg[mark]!=seg[i]:
            continue
        signed=side*((a[mark]+b[mark])/20.-startmid)
        maxfav=0.; maxadverse=0.; first05=0.; first1=0.
        for ix in range(i,mark+1):
            movement=side*((a[ix]+b[ix])/20.-startmid)
            maxfav=max(maxfav,movement);maxadverse=max(maxadverse,-movement)
            if first05==0. and abs(movement)>=.5-1e-9: first05=np.sign(movement)
            if first1==0. and abs(movement)>=unit-1e-9: first1=np.sign(movement)
        values[j,0]=signed; values[j,1]=maxfav; values[j,2]=maxadverse
        values[j,3]=first05; values[j,4]=first1; values[j,5]=maxfav+maxadverse
        out=index_at(raw,t,seg,target+NS//10)
        if entry_same and out>=first and seg[out]==seg[i]:
            values[j,6]=(b[out]-a[first])/10. if side==1 else (b[first]-a[out])/10.
            values[j,7]=(b[first]-a[out])/10. if side==1 else (b[out]-a[first])/10.
    return values,pace


def label(path,data=None):
    dest=MICRO/path.name
    if dest.exists():return
    f=pd.read_parquet(path,columns=["decision_ns","side","y_deadline","unit","uid"])
    if not len(f):return
    data=tape(path.stem) if data is None else data
    rows=[]
    for r in f.itertuples():
        y,pace=one(*data,r.decision_ns,r.side,r.y_deadline,r.unit)
        x={"uid":r.uid,"pace12_s":pace}
        for i,w in enumerate(HORIZONS):
            for c,v in zip(("dmid","mfe","mae","first05","first1","swing","with","against"),y[i]):
                x[f"t{w}_{c}"]=v
        rows.append(x)
    pd.DataFrame(rows).to_parquet(dest,index=False,compression="zstd")


def run():
    MICRO.mkdir(exist_ok=True)
    for n,path in enumerate(sorted(DEST.glob("*.parquet"))):
        label(path)
        if (n+1)%30==0:print(n+1,path.stem,flush=True)


if __name__=="__main__":
    run()
