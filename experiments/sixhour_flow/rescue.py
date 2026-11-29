"""Counterfactual one-ounce recovery decisions after an actually marked adverse excursion."""
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,NS
from .features import OUT,trades_source
from .organizer import DEST

RESCUE=OUT/"rescue"
LAG=NS//10


@njit(nogil=True)
def price(b,a,idx,side,opening):
    return (a[idx] if (side>0)==opening else b[idx])/10.


@njit(nogil=True)
def track(raw,t,b,a,seg,now,direction,deadline,unit):
    entry=now+LAG;at=index_at(raw,t,seg,now);i=index_at(raw,t,seg,entry)
    # The two decision timestamps and their respective already-observed worst marks.
    signals=np.full(2,-1,dtype=np.int64);lows=np.full(2,np.nan)
    if min(i,at)<0 or seg[at]!=seg[i]:return np.nan,np.nan,-1,-1,-1,signals,lows
    paid=price(b,a,i,direction,True)
    reason=0;terminal=max(entry,deadline);low=0.
    if entry<deadline:
        for j in range(i,np.searchsorted(t,deadline,"right")):
            if seg[j]!=seg[i]:return paid,np.nan,-1,-1,-1,signals,lows
            stamp=max(entry,t[j]);value=direction*(price(b,a,j,direction,False)-paid)
            low=min(low,value)
            if value<=-3.*unit+1e-8:
                reason=2;terminal=stamp;break
            if signals[0]>=0 and value>=-1e-8:
                reason=1;terminal=stamp;break
            if signals[0]<0 and value>=2.*unit-1e-8:
                reason=3;terminal=stamp;break
            if stamp>=deadline:continue
            if signals[0]<0 and value<=-unit+1e-8:
                signals[0]=stamp;lows[0]=low
            elif signals[0]>=0 and signals[1]<0 and value-low>=.5*unit-1e-8:
                signals[1]=stamp;lows[1]=low
        if reason==0:
            stop=index_at(raw,t,seg,deadline)
            if stop<i or seg[stop]!=seg[i]:return paid,np.nan,-1,-1,-1,signals,lows
    out=index_at(raw,t,seg,terminal+LAG)
    cash=np.nan if out<i or seg[out]!=seg[i] else direction*(price(b,a,out,direction,False)-paid)
    return paid,cash,terminal,terminal+LAG,reason,signals,lows


@njit(nogil=True)
def extra(raw,t,b,a,seg,signal,side,terminal):
    if min(signal,terminal)<0:return np.nan,-1
    sent=signal+LAG;exit_ns=max(sent,terminal)+LAG
    j=index_at(raw,t,seg,signal);i=index_at(raw,t,seg,sent);k=index_at(raw,t,seg,exit_ns)
    if min(j,i,k)<0 or seg[j]!=seg[k] or seg[j]!=seg[i]:return np.nan,-1
    return side*(price(b,a,k,side,False)-price(b,a,i,side,True)),exit_ns


def state(data,tradetime,cum,signed,signal,origin,side,paid,unit,low,dwell,volume):
    raw,t,b,a,seg=data
    lookup=signal-np.arange(61,dtype=np.int64)*NS
    ix=np.searchsorted(t,lookup,side="right")-1
    assert min(ix)>=0 and np.all(seg[ix]==seg[ix[0]])
    m=(a[ix]+b[ix])/20.;spread=(a[ix]-b[ix])/10.
    here=side*(price(b,a,ix[0],side,False)-paid)
    x=dict(age=(signal-origin)/NS,adverse=-here/unit,low=-low/unit,from_low=(here-low)/unit,
           spread=spread[0],dwell_gap=side*(m[0]-dwell)/unit,volume_gap=side*(m[0]-volume)/unit)
    for w in (5,30,60):
        window=m[:w+1];travel=np.abs(np.diff(window)).sum();net=side*(m[0]-m[w]);s=spread[:w+1]
        l,r=tradetime.searchsorted([signal-w*NS,signal],"right");v=cum[r]-cum[l]
        x.update({f"s{w}_eff":net/max(.1,travel),f"s{w}_move":net/unit,f"s{w}_volume":np.log1p(v),
                  f"s{w}_signed":side*(signed[r]-signed[l])/max(v,1.),f"s{w}_impact":net/np.sqrt(max(1,v)),
                  f"s{w}_spread":s.mean(),f"s{w}_churn":np.mean(np.abs(np.diff(s))>.01)})
    return x


def day(path):
    dest=RESCUE/path.name;cases=RESCUE/"states"/path.name
    if dest.exists() and cases.exists():return
    f=pd.read_parquet(path,columns=["uid","date","decision_ns","side","mid","unit","y_deadline","dwell_center","volume_center"])
    data=tape(path.stem)
    trades=pd.read_parquet(trades_source(path.stem),columns=["ts_recv","side","size"])
    v=trades["size"].to_numpy().astype(float);tt=trades.ts_recv.to_numpy()
    ag=trades.side.map({65:-1.,66:1.,78:0.})
    assert ag.notna().all()
    cum=np.r_[0.,np.cumsum(v)];signed=np.r_[0.,np.cumsum(v*ag.to_numpy())]
    offers=[];rechecks=[]
    for r in f.itertuples():
        for tag,side in (("with",r.side),("against",-r.side)):
            paid,base,end,closed,why,signals,lows=track(*data,r.decision_ns,side,r.y_deadline,r.unit)
            obj=dict(uid=r.uid,date=r.date,decision_ns=r.decision_ns,tag=tag,side=side,paid=paid,base=base,
                     end=closed,terminal=end,reason=why,horizon=r.y_deadline,unit=r.unit)
            for ix,k in enumerate(("dip","bounce")):
                signal=signals[ix]
                obj[k+"_signal"]=signal
                for act,direction in (("same",side),("flip",-side)):
                    if signal>=0:
                        value,ex=extra(*data,signal,direction,end)
                    else:value,ex=(0.,end) if why>=0 else (np.nan,-1)
                    obj[k+"_"+act]=value;obj[k+"_"+act+"_end"]=ex
                if signal>=0:
                    x=state(data,tt,cum,signed,signal,r.decision_ns,side,paid,r.unit,lows[ix],r.dwell_center,r.volume_center)
                    rechecks.append(dict(uid=r.uid,tag=tag,stage=k,signal=signal,**x))
            offers.append(obj)
    pd.DataFrame(offers).to_parquet(dest,index=False,compression="zstd")
    pd.DataFrame(rechecks).to_parquet(cases,index=False,compression="zstd")


def run():
    (RESCUE/"states").mkdir(exist_ok=True,parents=True)
    for i,path in enumerate(sorted(DEST.glob("*.parquet"))):
        day(path)
        if (i+1)%25==0:print(i+1,path.stem,flush=True)


if __name__=="__main__":run()
