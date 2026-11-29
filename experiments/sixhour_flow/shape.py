"""Published repeated approaches, excursions and contract effort around prior profiles."""
import numpy as np
import pandas as pd
from numba import njit
from .features import market_folder as folder
from .features import OUT,NS,trades_source
from .organizer import DEST

SHAPE=OUT/"shape"


@njit(nogil=True)
def loops(stamps,signed,cum):
    inside=False;active=False;out=0;index=0;peak=0.;cross=0;count=0;last_inside=-1
    tops=np.full(3,np.nan);duration=np.full(3,np.nan);used=np.full(3,np.nan)
    for i in range(len(signed)):
        z=signed[i]
        if abs(z)<=.5+1e-8:
            if active and out==1:
                tops[:2]=tops[1:];duration[:2]=duration[1:];used[:2]=used[1:]
                tops[2]=peak;duration[2]=(stamps[i]-stamps[index])/NS;used[2]=cum[i]-cum[index]
                count+=1
            active=False;inside=True;last_inside=i
        elif active:
            if np.sign(z)!=out:
                cross+=1;active=False;inside=False
            else:
                peak=max(peak,abs(z))
        elif inside and abs(z)>=1.-1e-8:
            out=1 if z>0 else -1
            active=True;inside=False;index=last_inside;peak=abs(z)
    age=(stamps[-1]-stamps[last_inside])/NS if last_inside>=0 else np.nan
    now_peak=peak if active and out==1 else np.nan
    return (float(count),float(cross),tops[2],tops[1],tops[2]-tops[1],duration[2],
            duration[2]-duration[1],used[2]/tops[2] if tops[2]>0 else np.nan,
            now_peak,now_peak-signed[-1],age)


def pivots(times,px,di,center,outside):
    if len(times)<2:
        selected=np.zeros(0,dtype=int)
    else:
        selected=np.flatnonzero(di[1:]!=di[:-1])
    edges=outside*(px[selected]-center)
    vals=[]
    for di_target in (-outside,outside):
        use=(di[selected]==di_target)&(edges>=-1e-8)
        ids=selected[use]
        distances=edges[use]
        last=distances[-1] if len(ids) else np.nan
        prev=distances[-2] if len(ids)>1 else np.nan
        length=(times[ids[-1]+1]-times[ids[-2]+1])/NS if len(ids)>1 else np.nan
        vals.extend([float(len(ids)),last,prev,last-prev,length])
    return vals


LOOP_COLS=["completed","skipped_center","last_excursion","prev_excursion","excursion_growth","last_duration",
           "duration_growth","volume_per_usd","open_peak","open_recovery","last_touch_age"]
PIVOT_COLS=[name+"_"+f for name in ("approach","rejection") for f in ("count","last","prev","growth","interval")]
COLS=LOOP_COLS+PIVOT_COLS


def label(path):
    dest=SHAPE/path.name
    if dest.exists():return
    f=pd.read_parquet(path,columns=["uid","decision_ns","mid","dwell_center","volume_center","null_center"])
    base=folder(path.stem)
    s=pd.read_parquet(base/"seconds.parquet",columns=["t","bid","ask","seg"])
    br=pd.read_parquet(base/"bricks.parquet").query("sc==100")
    tr=pd.read_parquet(trades_source(path.stem),columns=["ts_recv","size"])
    st=s.t.to_numpy();bt=br.t.to_numpy();di=br.di.to_numpy();px=br.px.to_numpy()
    mt=(s.bid+s.ask).to_numpy()/2;tt=tr.ts_recv.to_numpy()
    volume=np.r_[0.,np.cumsum(tr["size"].to_numpy(),dtype="float64")]
    rows=[]
    for r in f.itertuples():
        now=r.decision_ns
        l,k=st.searchsorted([now-960*NS,now],"right")
        times=np.r_[st[l:k],now]
        mid=np.r_[mt[l:k],r.mid]
        cv=volume[tt.searchsorted(times,"right")]
        a,b=bt.searchsorted([now-960*NS,now],"right")
        for kind in ("dwell","volume","null"):
            center=getattr(r,kind+"_center")
            if not 1.5-1e-8<=abs(center-r.mid)<=8+1e-8:continue
            outside=1 if r.mid>center else -1
            values=loops(times,(mid-center)*outside,cv)
            p=pivots(bt[a:b],px[a:b],di[a:b],center,outside)
            rows.append(dict(uid=r.uid,kind=kind,**dict(zip(COLS,[*values,*p]))))
    pd.DataFrame(rows).to_parquet(dest,index=False,compression="zstd")


def run():
    SHAPE.mkdir(exist_ok=True)
    for i,path in enumerate(sorted(DEST.glob("*.parquet"))):
        label(path)
        if (i+1)%50==0:print(i+1,flush=True)


if __name__=="__main__":
    run()
