"""Recompute all affected point-in-time features after applying published venue holidays."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .build import OUT,KEY,asof,tape
from .calendar_review import open_ref
from .learn import feature_frame,main as fit,read
from .evaluate import discrimination,reactions,replay
from .levels import LevelMemory,local_features,schedule
from .paths import NS
from experiments.small_take_player.context import main_hours
from experiments.small_take_player.inputs import folder

DEST=OUT/"venue_model"


def correction(job):
    day,g=job
    raw,t,b,a,seg=tape(day)
    mid=(b+a)/20
    starts=np.maximum.accumulate(np.where(np.r_[True,np.diff(seg)!=0],np.arange(len(t)),0))
    z=pd.read_parquet(folder(day)/"zones.parquet",filters=[("origin","==",0),("sc",">=",100)]).sort_values("t")
    zones=z.t.to_numpy(),z.center.to_numpy(),("RE"+z.sc.astype(str)).to_numpy()
    memory=LevelMemory(t,b,a,seg)
    anchors=[]
    for pub,name in schedule(day):
        names=[n for n in name.split("+") if open_ref(n,day)]
        if names:
            j=asof(raw,t,seg,pub)
            anchors.append((pub,"+".join(names),mid[j] if j>=0 else np.nan))
    times=np.array([v[0] for v in anchors])
    updates=[]
    for r in g.itertuples():
        now=r.signal_ns
        nx=times.searchsorted(r.entry_ns,"right")
        qt,name=anchors[nx][:2] if nx<len(times) else (main_hours(day)[1],"session_end")
        row=dict(idx=r.Index,next_clock=name,next_minutes=(qt-now)/NS/60)
        i=asof(raw,t,seg,now)
        if i>=0:
            now30=asof(raw,t,seg,now-30*NS)
            hist=mid[now30:i+1] if now30>=0 and seg[now30]==seg[i] else np.array([np.nan])
            row.update(local_features(r,mid[i],hist[0],hist.min(),hist.max(),now,zones,anchors,memory,t[starts[i]]))
        updates.append(row)
    return pd.DataFrame(updates).set_index("idx")


def main():
    f=feature_frame()
    affected=[day for day in f.day.unique() if any(not open_ref(n,day) for _,a in schedule(day) for n in a.split("+"))]
    with ProcessPoolExecutor(2) as pool:
        changes=pd.concat(list(pool.map(correction,f[f.day.isin(affected)].groupby("day"))))
    f.loc[changes.index,changes.columns]=changes
    for col in ("next_clock","ahead_src","back_src"):
        assert all(open_ref(n,d) for name,d in zip(f[col],f.day) if isinstance(name,str) for n in name.split("+"))
    fit(f,DEST)
    x=pd.read_parquet(DEST/"decisions.parquet")
    target=pd.read_parquet(OUT/"opening_profiles.parquet")
    discrimination(x,target,DEST)
    reactions(x,read("oracle"),target,DEST)
    replay(x,read("arms"),DEST)


if __name__=="__main__":
    main()
