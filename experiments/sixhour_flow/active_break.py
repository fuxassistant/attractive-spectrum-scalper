"""Causal two-sided activation on a predicted active window, with native market execution."""
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,NS
from experiments.small_take_player.inputs import SEP,ARCH,HISTORY,is_sep
from .features import OUT,trades_source
from .organizer import DEST
from .event_execution import pay
from .rescue import state

ACTIVE=OUT/"active_break"


def duplicates(day):
    path=(SEP/day if is_sep(day) else ARCH/"market"/HISTORY[day]["key"])/"quotes.parquet"
    q=pd.read_parquet(path,columns=["available_ns","bid_nano","ask_nano","valid","epoch","bid_size","ask_size"])
    q=q[q.available_ns.duplicated(keep=False)].copy()
    if q.empty:return np.zeros(0,dtype="int64"),np.empty((0,4)),0
    q["ok"]=q.valid&(q.bid_nano>0)&(q.ask_nano>q.bid_nano)&(q.bid_size>0)&(q.ask_size>0)
    q["mid"]=(q.ask_nano+q.bid_nano)/(2*NS)
    q["bid"]=q.bid_nano/NS;q["ask"]=q.ask_nano/NS
    a=q.groupby("available_ns",sort=True).agg(ok=("ok","all"),epochs=("epoch","nunique"),
            mid_min=("mid","min"),mid_max=("mid","max"),ask_min=("ask","min"),bid_max=("bid","max"))
    g=a[a.ok&(a.epochs==1)]
    return g.index.to_numpy(),g[["mid_min","mid_max","ask_min","bid_max"]].to_numpy(),len(a)


@njit(nogil=True)
def trigger(raw,t,b,a,seg,dp,packet,now,until,center,step,firm):
    i=index_at(raw,t,seg,now)
    if i<0:return -1,-1,0,0
    side=0;stamp=until;spans=0;reason=0
    for j in range(i,np.searchsorted(t,until,"left")):
        if seg[j]!=seg[i]:reason=-1;stamp=t[j];break
        lo=(a[j]/10.) if firm else (a[j]+b[j])/20.
        hi=(b[j]/10.) if firm else lo
        spans+=int(b[j]/10.<=center-step+1e-8 and a[j]/10.>=center+step-1e-8)
        if hi>=center+step-1e-8:side=1
        elif lo<=center-step+1e-8:side=-1
        if side:
            reason=1;stamp=max(now,t[j]);break
    a0=np.searchsorted(dp,now,"right");a1=np.searchsorted(dp,stamp,"right")
    for k in range(a0,a1):
        if dp[k]>=until:break
        lower=packet[k,2] if firm else packet[k,0]
        upper=packet[k,3] if firm else packet[k,1]
        if lower<=center-step+1e-8 and upper>=center+step-1e-8:return -2,dp[k],0,spans
    if not side and reason==0:
        j=index_at(raw,t,seg,until)
        if j<i or seg[j]!=seg[i]:reason=-1
    return reason,stamp,side,spans


def day(path):
    dest=ACTIVE/path.name;exfile=ACTIVE/"states"/path.name;receipt=ACTIVE/"packets"/path.name
    if all(p.exists() for p in (dest,exfile,receipt)):return
    f=pd.read_parquet(path,columns=["uid","decision_ns","mid","unit","side","dwell_center","volume_center","y_deadline"])
    name=path.stem;data=tape(name);raw,t,b,a,seg=data
    measured=raw,t,b/10.,a/10.,seg
    dp,pub,nd=duplicates(name)
    tr=pd.read_parquet(trades_source(name),columns=["ts_recv","size","side"])
    tt=tr.ts_recv.to_numpy();qty=tr["size"].to_numpy().astype(float);ag=tr.side.map({65:-1.,66:1.,78:0.})
    assert ag.notna().all()
    cv=np.r_[0.,np.cumsum(qty)];signed=np.r_[0.,np.cumsum(qty*ag.to_numpy())]
    rows=[];states=[]
    for r in f.itertuples():
        now=r.decision_ns;until=min(now+30*NS,r.y_deadline)
        for basis,step in (("half_usd",.5),("half_unit",.5*r.unit)):
            for mark,firm in (("mid",False),("whole",True)):
                key,status,side,wide=trigger(*data,dp,pub,now,until,r.mid,step,firm)
                rec=dict(uid=r.uid,date=name,decision_ns=now,basis=basis,mark=mark,state=key,trigger=status,
                         activate_side=side,step=step,unit=r.unit,wide_quotes=wide,deadline=r.y_deadline)
                for tag,orient in (("follow",side),("fade",-side)):
                    for arm in ("30s","sym","runner"):
                        if key==1:
                            close=min(r.y_deadline,status+(30 if arm=="30s" else 120)*NS)
                            distance=1e12 if arm=="30s" else (r.unit/2 if arm=="sym" else r.unit)
                            cash,end,why,_,_=pay(*measured,status,orient,close,distance,NS//10,arm=="runner")
                        else:cash,end,why=(0.,until,-2) if key==0 else (np.nan,-1,-1)
                        rec[tag+"_"+arm]=cash;rec[tag+"_"+arm+"_end"]=end;rec[tag+"_"+arm+"_why"]=why
                if key==1:
                    x=state(data,tt,cv,signed,status,now,side,r.mid,r.unit,0.,r.dwell_center,r.volume_center)
                    x["align"]=side*r.side;x["jump"]=x["adverse"]*-r.unit-step
                    states.append(dict(uid=r.uid,basis=basis,mark=mark,**x))
                rows.append(rec)
    pd.DataFrame(rows).to_parquet(dest,index=False,compression="zstd")
    pd.DataFrame(states).to_parquet(exfile,index=False,compression="zstd")
    pd.DataFrame([dict(date=name,duplicate_packets=nd,valid_packets=len(dp),offers=len(f))]).to_parquet(receipt,index=False)


def run():
    for d in (ACTIVE/"states",ACTIVE/"packets"):d.mkdir(parents=True,exist_ok=True)
    for i,p in enumerate(sorted(DEST.glob("*.parquet"))):
        day(p)
        if (i+1)%30==0:print(i+1,p.stem,flush=True)


if __name__=="__main__":run()
