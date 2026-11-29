"""Completed-session range edges and interior controls on identical Renko decision clocks."""
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from experiments.session_poi_profile.build import boundaries,PHASES
from .features import market_folder as folder
from .features import NS,OUT
from .organizer import DEST
from .poc import execute

EDGES=OUT/"session_edges"


@njit(nogil=True)
def states(t,mid,segments,i0,phase_start,offered,center,exterior):
    result=np.full((len(offered),6),np.nan)
    if i0<0:return result
    i=i0;segment=segments[i0]
    armed=True;entries=0;used=0;incoming=0;side=0
    beyond_since=-1;accepted=False;first=-1
    for h,stamp in enumerate(offered):
        while i<len(t) and t[i]<=stamp:
            if segments[i]!=segment:return result
            now=max(phase_start,t[i]);z=exterior*(mid[i]-center)
            if beyond_since>=0 and now-beyond_since>=30*NS:accepted=True
            if z>=1-1e-8:
                if beyond_since<0:beyond_since=now
            else:beyond_since=-1
            if abs(z)>=2-1e-8:armed=True
            if abs(z)>.75+1e-8:side=1 if z>0 else -1
            elif armed:
                entries+=1;incoming=side;first=now;armed=False
            i+=1
        z=exterior*(mid[i-1]-center)
        if beyond_since>=0 and stamp-beyond_since>=30*NS:accepted=True
        if abs(z)<=.75+1e-8 and entries>used and entries>0:
            result[h,0]=entries;result[h,1]=incoming;result[h,2]=1. if accepted else 0.
            result[h,3]=(stamp-first)/NS;result[h,4]=z;result[h,5]=1. if first==phase_start else 0.
            used=entries
    return result


@njit(nogil=True)
def outcome(raw,t,b,a,segments,now,deadline,center,exterior):
    i=index_at(raw,t,segments,now);last=index_at(raw,t,segments,deadline)
    if i<0:return np.nan,np.nan,np.nan,np.nan,np.nan
    start=segments[i];complete=last>=i and segments[last]==start
    first=0;external=False;internal=False;beyond=-1;accepted=False
    for j in range(i,np.searchsorted(t,deadline,"right")):
        if segments[j]!=start:break
        z=exterior*((a[j]+b[j])/20.-center);stamp=max(now,t[j])
        if beyond>=0 and stamp-beyond>=30*NS:accepted=True
        if z>=1-1e-8:
            if beyond<0:beyond=stamp
        else:beyond=-1
        if z>=2-1e-8:external=True
        if z<=-2+1e-8:internal=True
        if first==0 and external:first=1
        if first==0 and internal:first=-1
    if complete and beyond>=0 and deadline-beyond>=30*NS:accepted=True
    return (float(first) if first or complete else np.nan,
            1. if external else (0. if complete else np.nan),
            1. if internal else (0. if complete else np.nan),
            1. if accepted else (0. if complete else np.nan),1. if complete else 0.)


def produce(path):
    dest=EDGES/path.name
    if dest.exists():return
    date=path.stem
    f=pd.read_parquet(path,columns=["uid","decision_ns","mid","side","unit","y_deadline","maturity"])
    s=pd.read_parquet(folder(date)/"seconds.parquet",columns=["t","bid","ask"])
    sec=s.t.to_numpy();clock=boundaries(date)
    px=(s.bid+s.ask).to_numpy()/2
    data=tape(date);raw,t,b,a,segments=data;mid=(a+b)/20.
    rows=[];coverage=[]
    for phase in range(1,4):
        origin=clock[phase];end=clock[phase+1]
        past=px[(sec>=clock[phase-1])&(sec<origin)];valid=np.isfinite(past)
        g=f[(f.decision_ns>=origin)&(f.decision_ns+2*NS//10<end)]
        i0=index_at(raw,t,segments,origin)
        coverage.append(dict(date=date,phase=PHASES[phase],coverage=np.mean(valid) if len(valid) else 0.,
                             previous_seconds=valid.sum(),offered=len(g),supported_open=int(i0>=0)))
        if not len(past) or np.mean(valid)<.985 or i0<0 or g.empty:continue
        lo=np.nanmin(past);hi=np.nanmax(past);width=hi-lo
        if width<4:continue
        positions=g.decision_ns.to_numpy()
        for kind,offset in (("edge",0.),("interior",.25)):
            for outward,center in ((1,hi-offset*width),(-1,lo+offset*width)):
                st=states(t,mid,segments,i0,origin,positions,center,outward)
                for j in np.where(np.isfinite(st[:,0]))[0]:
                    r=g.iloc[j];now=int(r.decision_ns);limit=min(int(r.y_deadline),end)
                    trial,source,accepted,age,z,starts=st[j]
                    obs=outcome(*data,now,limit,center,outward)
                    rec=dict(uid=r.uid,date=date,decision_ns=now,maturity=int(r.maturity),kind=kind,
                             phase=PHASES[phase],outward=outward,center=center,width=width,side=int(r.side),
                             unit=r.unit,trial=int(trial),incoming=int(source),accepted=accepted,age=age,z=z,
                             initial=starts,deadline=limit,align=outward*r.side,remaining=(end-now)/NS)
                    rec.update(zip(("first","out_seen","in_seen","accepted_future","complete"),obs))
                    for name,direction in (("push",outward),("fade",-outward)):
                        p,exit_ns,reason=execute(*data,now,direction,limit,center,2.,2.,False,NS//10)
                        rec[name]=p;rec[name+"_end"]=exit_ns;rec[name+"_reason"]=reason
                    rows.append(rec)
    pd.DataFrame(rows).to_parquet(dest,index=False,compression="zstd")
    pd.DataFrame(coverage).to_parquet(EDGES/"coverage"/path.name,index=False)


def run():
    (EDGES/"coverage").mkdir(parents=True,exist_ok=True)
    for i,path in enumerate(sorted(DEST.glob("*.parquet"))):
        produce(path)
        if (i+1)%40==0:print(i+1,path.stem,flush=True)


if __name__=="__main__":run()
