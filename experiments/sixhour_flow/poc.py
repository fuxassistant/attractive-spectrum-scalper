"""Same-distance genuine and mirrored POI returns at each valid Renko clock."""
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,NS
from .features import OUT
from .organizer import DEST

POC=OUT/"poc"


@njit(nogil=True)
def physical(raw,t,b,a,seg,start,finish,mid,dist,side):
    i=index_at(raw,t,seg,start)
    j=index_at(raw,t,seg,finish)
    if i<0: return np.nan,np.nan,np.nan,np.nan,np.nan,np.nan
    complete=j>=i and seg[j]==seg[i]
    ever=False;mirror=False;cross=False;outcross=False
    first=0
    maxrisk=0.
    for k in range(i,np.searchsorted(t,finish,"right")):
        if seg[k]!=seg[i]: break
        z=side*((a[k]+b[k])/20.-mid)
        if not ever: maxrisk=max(maxrisk,-z)
        if z>=dist-.5-1e-7:cross=True
        if z<=-dist+.5+1e-7:outcross=True
        if abs(z-dist)<=.5+1e-7: ever=True
        if abs(z+dist)<=.5+1e-7: mirror=True
        if first==0:
            if cross: first=1
            elif outcross:first=-1
    return (1. if ever else (0. if complete else np.nan),
            1. if mirror else (0. if complete else np.nan),
            1. if cross else (0. if complete else np.nan),
            1. if outcross else (0. if complete else np.nan),
            float(first) if first or complete else np.nan,maxrisk if ever or complete else np.nan)


@njit(nogil=True)
def execute(raw,t,b,a,seg,now,side,deadline,mid,distance,gap,runner,lag):
    i=index_at(raw,t,seg,now+lag)
    start=index_at(raw,t,seg,now)
    if min(i,start)<0 or seg[i]!=seg[start]:
        return np.nan,-1,-1
    paid=(a[i] if side==1 else b[i])/10.
    if now+lag>=deadline:
        closed=now+2*lag
        out=index_at(raw,t,seg,closed)
        if out<i or seg[out]!=seg[i]: return np.nan,-1,-1
        mark=(b[out] if side==1 else a[out])/10.
        return (mark-paid)*side,closed,0
    stop=-distance
    best=-np.inf
    reason=0;stamp=deadline
    for j in range(i,np.searchsorted(t,deadline,"right")):
        if seg[j]!=seg[i]: return np.nan,-1,-1
        mark=(b[j] if side==1 else a[j])/10.
        z=side*(mark-mid)
        best=max(best,z)
        if z<=stop+1e-8:
            reason=3 if stop>-distance else 2
        elif not runner and z>=distance-1e-8:
            reason=1
        if reason:
            stamp=max(t[j],now+lag)
            break
        if runner and best>=distance-1e-8:
            stop=max(stop,best-gap)
    closed=stamp+lag
    j=index_at(raw,t,seg,closed)
    if j<i or seg[i]!=seg[j]:return np.nan,-1,-1
    mark=(b[j] if side==1 else a[j])/10.
    return (mark-paid)*side,closed,reason


def label(day):
    dest=POC/(day+".parquet")
    if dest.exists(): return
    cols=["uid","decision_ns","side","mid","unit","y_deadline","dwell_center","volume_center","null_center"]
    f=pd.read_parquet(DEST/(day+".parquet"),columns=cols)
    if not len(f):return
    data=tape(day)
    rows=[]
    for r in f.itertuples():
        for kind in ("dwell","volume","null"):
            center=getattr(r,kind+"_center")
            dist=abs(center-r.mid)
            if not 1.5-1e-8<=dist<=8+1e-8:continue
            side=1 if center>r.mid else -1
            x=dict(uid=r.uid,date=day,decision_ns=r.decision_ns,kind=kind,center=center,dist=dist,side=side,
                   aligned=side*r.side,unit=r.unit)
            y=physical(*data,r.decision_ns,r.y_deadline,r.mid,dist,side)
            x.update(zip(("eventual","eventual_mirror","cross","mirror_cross","first","risk_to_touch"),y))
            for who,sign in (("toward",side),("mirror",-side)):
                for arm,runner in (("fixed",False),("runner",True)):
                    gap=max(r.unit,(dist-.5)/2)
                    p,end,status=execute(*data,r.decision_ns,sign,r.y_deadline,r.mid,dist-.5,gap,runner,NS//10)
                    x[who+"_"+arm]=p;x[who+"_"+arm+"_end"]=end;x[who+"_"+arm+"_status"]=status
            rows.append(x)
    pd.DataFrame(rows).to_parquet(dest,index=False,compression="zstd")


def run():
    POC.mkdir(exist_ok=True)
    for i,path in enumerate(sorted(DEST.glob("*.parquet"))):
        label(path.stem)
        if (i+1)%30==0: print(i+1,path.stem,flush=True)


if __name__=="__main__":
    run()
