"""Pathwise executable risk and comparable alternative stop/take distances on native GC."""
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,NS
from .features import OUT
from .organizer import DEST

RISK=OUT/"risk_paths"
DIST=(1,2,3,4)


@njit(nogil=True)
def scan(raw,t,b,a,seg,now,side,deadline,u):
    lag=NS//10
    entry=now+lag
    i=index_at(raw,t,seg,entry);origin=index_at(raw,t,seg,now)
    summary=np.full(5,np.nan)
    actions=np.full((4,4,3),np.nan)
    if min(i,origin)<0 or seg[i]!=seg[origin]:
        return summary,actions
    paid=(a[i] if side>0 else b[i])/10.
    if entry>=deadline:
        closed=entry+lag
        out=index_at(raw,t,seg,closed)
        if out<i or seg[out]!=seg[i]: return summary,actions
        best=0.;worst=0.;drop=0.
        for j in range(i,out+1):
            pnl=side*((b[j] if side>0 else a[j])/10.-paid)
            best=max(best,pnl);worst=max(worst,-pnl);drop=max(drop,best-pnl)
        summary[:]=np.array([best,worst,drop,worst,0.])
        for ri in range(4):
            for si in range(4):
                actions[ri,si,0]=side*((b[out] if side>0 else a[out])/10.-paid)
                actions[ri,si,1]=closed-now
                actions[ri,si,2]=0
        return summary,actions
    up=np.full(4,-1,dtype=np.int64);dn=np.full(4,-1,dtype=np.int64)
    best=0.;worst=0.;drawdown=0.;pre2=np.nan
    hit_gap=False
    end=index_at(raw,t,seg,deadline+lag)
    full=end>=i and seg[end]==seg[i]
    stop=np.searchsorted(t,deadline,"right")
    for j in range(i,stop):
        if seg[j]!=seg[i]:
            hit_gap=True
            break
        value=side*((b[j] if side>0 else a[j])/10.-paid)
        best=max(best,value);worst=max(worst,-value);drawdown=max(drawdown,best-value)
        for n in range(4):
            if up[n]<0 and value>=(n+1)*u-1e-8:
                up[n]=max(entry,t[j])
                if n==1:pre2=worst
            if dn[n]<0 and value<=-(n+1)*u+1e-8:dn[n]=max(entry,t[j])
    if full and not hit_gap:
        for j in range(stop,end+1):
            value=side*((b[j] if side>0 else a[j])/10.-paid)
            best=max(best,value);worst=max(worst,-value);drawdown=max(drawdown,best-value)
        summary[0]=best;summary[1]=worst;summary[2]=drawdown
        if np.isnan(pre2):pre2=worst
    summary[3]=pre2
    if up[1]>=0:summary[4]=1.
    elif full:summary[4]=0.
    for reward in range(4):
        for risk in range(4):
            timer=deadline;why=0
            if up[reward]>=0:timer=up[reward];why=1
            if dn[risk]>=0 and dn[risk]<=timer:timer=dn[risk];why=2
            if why==0 and not full:continue
            out=index_at(raw,t,seg,timer+lag)
            if out<i or seg[out]!=seg[i]:continue
            actions[reward,risk,0]=side*((b[out] if side>0 else a[out])/10.-paid)
            # The intraday nanosecond offset is exactly representable as float64 here.
            actions[reward,risk,1]=(timer+lag)-now
            actions[reward,risk,2]=why
    return summary,actions


def day(path):
    dest=RISK/path.name
    if dest.exists():return
    f=pd.read_parquet(path,columns=["uid","decision_ns","side","y_deadline","unit",
                                    "y_with_fixed_100_cash","y_against_fixed_100_cash","y_with_fixed_100_end","y_against_fixed_100_end"])
    data=tape(path.stem)
    rows=[]
    for r in f.itertuples():
        x={"uid":r.uid}
        for name,side in (("with",r.side),("against",-r.side)):
            for label,until in (("30s",r.decision_ns+30*NS),("120s",r.decision_ns+120*NS),("event",r.y_deadline)):
                stats,actions=scan(*data,r.decision_ns,side,until,r.unit)
                for k,v in zip(("mfe","mae","draw","risk_to2","hit2"),stats):x[f"{name}_{label}_{k}"]=v
                if label!="event":continue
                for reward in DIST[:3]:
                    for risk in DIST:
                        cash,offset,status=actions[reward-1,risk-1]
                        term=int(r.decision_ns+int(offset)) if np.isfinite(offset) else -1
                        tag=f"{name}_t{reward}_s{risk}"
                        x[tag+"_cash"]=cash;x[tag+"_end"]=term
                        if reward==risk==2:
                            observed=getattr(r,f"y_{name}_fixed_100_cash")
                            expected_end=getattr(r,f"y_{name}_fixed_100_end")
                            assert np.isclose(cash,observed,equal_nan=True), (path.stem,r.uid,name,cash,observed,term,expected_end)
                            assert term==expected_end, (path.stem,r.uid,name,term,expected_end)
        rows.append(x)
    pd.DataFrame(rows).to_parquet(dest,index=False,compression="zstd")


def run():
    RISK.mkdir(exist_ok=True)
    for i,path in enumerate(sorted(DEST.glob("*.parquet"))):
        day(path)
        if (i+1)%30==0:print(i+1,path.stem,flush=True)


if __name__=="__main__":
    run()
