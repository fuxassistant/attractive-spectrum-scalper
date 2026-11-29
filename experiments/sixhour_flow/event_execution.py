"""Observe event-clock exits on executable native sides; reward units are USD/oz."""
import numpy as np
from numba import njit
from experiments.landmark_level_routes.paths import index_at,NS


@njit(nogil=True)
def pay(raw,t,b,a,seg,now,side,deadline,unit,latency,runner):
    start=now+latency
    event=index_at(raw,t,seg,now)
    i=index_at(raw,t,seg,start)
    if min(event,i)<0 or seg[event]!=seg[i]:
        return np.nan,-1,-1,np.nan,np.nan
    paid=a[i] if side==1 else b[i]
    if start>=deadline:
        closed=start+latency
        out=index_at(raw,t,seg,closed)
        if out<i or seg[out]!=seg[i]: return np.nan,-1,-1,np.nan,np.nan
        initial=side*((b[i] if side==1 else a[i])-paid)
        cash=side*((b[out] if side==1 else a[out])-paid)
        return cash,closed,0,max(0.,initial),max(0.,-initial)
    gap=2*unit
    best=0.; worst=0.; floor=-gap
    stamp=deadline
    reason=0
    end=np.searchsorted(t,deadline,"right")
    for j in range(i,end):
        if seg[j]!=seg[i]:
            return np.nan,-1,-1,np.nan,np.nan
        pnl=side*((b[j] if side==1 else a[j])-paid)
        best=max(best,pnl)
        worst=min(worst,pnl)
        if pnl<=floor+1e-8:
            reason=3 if runner and floor>-gap else 2
        elif not runner and pnl>=gap-1e-8:
            reason=1
        if reason:
            stamp=max(start,t[j])
            break
        if runner and best>=gap-1e-8:
            floor=max(floor,best-gap)
    closed=stamp+latency
    out=index_at(raw,t,seg,closed)
    if out<i or seg[out]!=seg[i]:
        return np.nan,-1,-1,np.nan,np.nan
    cash=side*((b[out] if side==1 else a[out])-paid)
    return cash,closed,reason,best,-worst
