"""Within a frozen corridor, wait for a live visit and inward response before arming a trade."""
import numpy as np
import pandas as pd
from . import engine as e,context
from .engine import OUT
from pathlib import Path

SECOND=e.SECOND
MODES=("first_wall","bounce","bounce_after_cross","bounce_after_roundtrip")

def starts(mid,valid,lo,hi):
    width=hi-lo
    out={}
    last=0
    transitions=0
    pending=0
    deadline=-1
    for j in range(min(360,len(mid)-2)):
        if not valid[j]:
            break
        p=(mid[j]-lo)/width
        if p<=-.2 or p>=1.2:
            break
        wall=1 if -.12<p<=.22 else (-1 if .78<=p<1.12 else 0)
        if wall:
            if last==-wall:
                transitions+=1
            last=wall
            pending=wall
            deadline=j+12
            out.setdefault("first_wall",(j,wall))
        elif pending and j<=deadline and ((pending==1 and .22<p<.46) or (pending==-1 and .54<p<.78)):
            for key,n in zip(MODES[1:],(0,1,2)):
                if transitions>=n:
                    out.setdefault(key,(j,pending))
            pending=0
    return out


def run(data_root=None):
    directory=Path(data_root) if data_root else Path("data/derived/feature_week_v2/final_parallel2/days")
    rows=[]
    for path in sorted(directory.iterdir()):
        if not path.is_dir(): continue
        d=context.load_day(path.resolve())
        times=d["t_ns"]
        origin=pd.Timestamp(path.name,tz="UTC").value
        for t in range(origin,origin+86400*SECOND,540*SECOND):
            i=times.searchsorted(t)
            if i==len(times) or times[i]!=t or not np.isfinite(d["B"][i]) or not d["valid"][i]: continue
            stop=times.searchsorted(t+540*SECOND)
            ids=((times[i:stop]-t)//SECOND).astype(int)
            good=np.zeros(540,bool)
            good[ids]=d["quote_valid"][i:stop] & (d["epoch"][i:stop]==d["epoch"][i])
            arrays=[]
            for f in ("bid","ask","mid"):
                a=np.full(540,np.nan);a[ids]=d[f][i:stop];arrays.append(a)
            b,c=d["B"][i],d["C"][i]
            entries=starts(arrays[2],good,b,c)
            for name in MODES:
                signal,side=entries.get(name,(-1,0))
                tr=[];u=0
                if side:
                    tr,u=e.simulate(*arrays,good,b,c,.22,False,.5,.12,120,False,False,signal,side)
                cash=sum(leg[8] for leg in tr)
                rows.append(dict(date=path.name,anchor_ns=t+SECOND,mode=name,signal=signal,side=side,n=len(tr),
                                 unknown=u,net=np.nan if u else cash))
    book=pd.DataFrame(rows)
    subset="feb" if data_root else "aug"
    book.to_parquet(OUT/f"reaction_{subset}.parquet",index=False)
    periods={"all":book.date.unique()} if data_root else {"fit":book[book.date<"2026-08-26"].date.unique(),
                  "cal":["2026-08-26"],"test":["2026-08-27","2026-08-28"]}
    rows=[]
    for period,dates in periods.items():
        part=book[book.date.isin(dates)]
        for mode,g in part.groupby("mode"):
            rows.append(dict(period=period,mode=mode,eligible=len(g),triggered=(g.side!=0).sum(),unknown=g.unknown.sum(),
                             known_fills=g.n.sum(),known_net=g.net.sum(),median_delay_s=g.signal[g.side!=0].median()))
    pd.DataFrame(rows).to_csv(OUT/f"reaction_{subset}.csv",index=False)

if __name__=="__main__":
    import sys
    run(*sys.argv[1:])

