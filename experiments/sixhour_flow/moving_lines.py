"""Separate a price return from the average rolling toward the observed price."""
import numpy as np
import pandas as pd
from numba import njit
from .features import market_folder as folder
from .features import OUT,NS
from .organizer import DEST

LINES=OUT/"lines"


@njit(nogil=True)
def converge(mid,line,from_ix,to_ix,seg,segment,origin,anchor,side):
    frozen=-1;moving=-1;mirror=-1;first=0
    price_part=np.nan;line_part=np.nan
    target=2.*origin-anchor
    complete=True;line_complete=True
    for k in range(from_ix,to_ix):
        if seg[k]!=segment or not np.isfinite(mid[k]):
            complete=False
            break
        if abs(mid[k]-anchor)<=.5+1e-8 and frozen<0:frozen=k
        if abs(mid[k]-target)<=.5+1e-8 and mirror<0:mirror=k
        if first==0:
            if side*(mid[k]-anchor)>=-.5-1e-8:first=1
            elif side*(mid[k]-target)<=.5+1e-8:first=-1
        if not np.isfinite(line[k]):
            line_complete=False
        elif moving<0 and abs(mid[k]-line[k])<=.5+1e-8:
            moving=k
            price_part=side*(mid[k]-origin)
            line_part=side*(anchor-line[k])
    return (1. if frozen>=0 else (0. if complete else np.nan),1. if moving>=0 else (0. if complete and line_complete else np.nan),
            1. if mirror>=0 else (0. if complete else np.nan),float(first) if first or complete else np.nan,
            price_part,line_part,float(frozen-from_ix+1) if frozen>=0 else np.nan,
            float(moving-from_ix+1) if moving>=0 else np.nan)


def flat_sma(history,origin):
    k=len(history)
    cumulative=np.r_[0.,np.cumsum(history)]
    n=np.arange(1,k+1)
    projected=(cumulative[-1]-cumulative[n]+n*origin)/k
    hit=np.flatnonzero(np.abs(projected-origin)<=.5+1e-8)
    return int(hit[0]+1) if len(hit) else np.nan


def day(path):
    dest=LINES/path.name
    if dest.exists():return
    event=pd.read_parquet(path,columns=["uid","decision_ns","mid","side","y_deadline","spread_now"])
    s=pd.read_parquet(folder(path.stem)/"seconds.parquet",columns=["t","seg","bid","ask","vw300","vw1800","vwlon"])
    m=(s.bid+s.ask)/2
    mid=m.to_numpy();seg=s.seg.to_numpy();t=s.t.to_numpy()
    lines={"VWAP5":s.vw300.to_numpy(),"VWAP30":s.vw1800.to_numpy(),"VWAP_London":s.vwlon.to_numpy()}
    for w in (300,1800):
        val=m.rolling(w,min_periods=w).mean().to_numpy()
        supported=seg[w-1:]==seg[:len(seg)-w+1]
        val[w-1:]=np.where(supported,val[w-1:],np.nan)
        lines["SMA"+str(w//60)]=val
    rows=[]
    for r in event.itertuples():
        i=t.searchsorted(r.decision_ns,"right")-1
        end=t.searchsorted(r.y_deadline,"right")
        for name,line in lines.items():
            anchor=line[i]
            distance=abs(anchor-r.mid)
            if not 1.5-1e-8<=distance<=8+1e-8:continue
            d=1 if anchor>r.mid else -1
            y=converge(mid,line,i+1,end,seg,seg[i],r.mid,anchor,d)
            zero=np.nan
            if name.startswith("SMA"):
                w=int(name[3:])*60
                zero=flat_sma(mid[i-w+1:i+1],r.mid)
            rows.append(dict(uid=r.uid,date=path.stem,kind=name,distance=distance,aligned=d*r.side,
                             quote_move60=d*(r.mid-mid[i-60]),slope60=d*(line[i]-line[i-60]),
                             flat_meet_s=zero,**dict(zip(("frozen","moving","mirror","first","price_part",
                                                        "line_part","frozen_s","moving_s"),y))))
    pd.DataFrame(rows).to_parquet(dest,index=False,compression="zstd")


def run():
    LINES.mkdir(exist_ok=True)
    for i,path in enumerate(sorted(DEST.glob("*.parquet"))):
        day(path)
        if (i+1)%50==0:print(i+1,flush=True)


if __name__=="__main__":
    run()
