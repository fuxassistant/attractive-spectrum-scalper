"""Market-order simulator in integer 0.05 USD/oz units. All prices are executable sides."""
from typing import NamedTuple

import numpy as np
from numba import njit

from .inputs import NS, MS100


UNKNOWN, TAKE, STOP, LOCK, TIMER, CUT = range(6)


class Path(NamedTuple):
    cash: int
    reason: int
    trigger: int
    end: int
    low: int
    high: int
    dd: int
    arm: int
    changed: int


@njit(cache=True)
def execution(t, seg, reference, when):
    k=np.searchsorted(t,when,side="right")-1
    if k<0 or when>t[-1] or when-t[k]>NS or seg[k]<0 or seg[k]!=reference:
        return -1
    return k


@njit(cache=True)
def bounds(t,b,a,b2,a2,first,last,side,size,basis,realized):
    liq=(b if side==1 else a) if size==1 else (b2 if side==1 else a2)
    value=realized+side*(size*liq[first]-basis)
    low=high=value
    dd=0
    for j in range(first+1,last+1):
        value=realized+side*(size*liq[j]-basis)
        high=max(high,value)
        low=min(low,value)
        dd=max(dd,high-value)
    return low,high,dd


@njit(cache=True)
def leg(t,b,a,b2,a2,seg,start,deadline,side,size,basis,realized,risk,take,mode):
    i=np.searchsorted(t,start,side="right")-1
    if i<0 or start>t[-1] or start-t[i]>NS or seg[i]<0:
        return Path(0,UNKNOWN,-1,-1,realized,realized,0,-1,0)
    liq=(b if side==1 else a) if size==1 else (b2 if side==1 else a2)
    floor=-risk
    peak=-10**9
    arm=-1
    why=TIMER
    signal=deadline
    last=np.searchsorted(t,deadline,side="right")
    for j in range(i,last):
        if seg[j]!=seg[i] or liq[j]<=0:
            return Path(0,UNKNOWN,-1,-1,0,0,0,arm,0)
        now=start if j==i else t[j]
        value=realized+side*(size*liq[j]-basis)
        peak=max(peak,value)
        if value>=take or value<=floor:
            why=TAKE if value>=take else (LOCK if arm>=0 else STOP)
            signal=now
            break
        if mode and value>=20 and arm<0:
            arm=now
        if arm>=0:
            floor=4 if mode==1 else max(6,peak-30)
    end=signal+MS100
    k=execution(t,seg,seg[i],end)
    if k<0 or liq[k]<=0:
        return Path(0,UNKNOWN,signal,-1,0,0,0,arm,0)
    # Depth is available on every valid publication in the covered lives, including in-flight marks.
    low,high,dd=bounds(t,b,a,b2,a2,i,k,side,size,basis,realized)
    cash=realized+side*(size*liq[k]-basis)
    return Path(cash,why,signal,end,low,high,dd,arm,0)


@njit(cache=True)
def first_state(t,b,a,seg,entry,deadline,side,paid):
    i=np.searchsorted(t,entry,side="right")-1
    low=high=0
    liq=b if side==1 else a
    for j in range(i,np.searchsorted(t,deadline,side="left")):
        if seg[j]!=seg[i]:
            break
        value=side*(liq[j]-paid)
        low=min(low,value)
        high=max(high,value)
        if value<=-80:
            break
        if abs(value)>=20:
            return (1 if value>0 else -1), (entry if i==j else t[j]), low, high
    return 0,-1,low,high


@njit(cache=True)
def intervention(t,b,a,b2,a2,seg,entry,deadline,side,paid,decision,hold,action):
    # Only called at the first adverse threshold. Bracket remains in force while amendment is pending.
    due=decision+MS100
    if due>=deadline or (hold.trigger>=0 and hold.trigger<=due):
        return hold
    e=np.searchsorted(t,entry,side="right")-1
    h=execution(t,seg,seg[e],due)
    if h<0:
        return Path(0,UNKNOWN,decision,-1,0,0,0,-1,1)
    liquid=b[h] if side==1 else a[h]
    cash=side*(liquid-paid)
    low,high,dd=bounds(t,b,a,b2,a2,e,h,side,1,paid,0)
    if action==0 or (action==1 and due+MS100>=deadline):
        return Path(cash,CUT,decision,due,low,high,dd,-1,1)
    if action==1:
        # First liquidate, then send the new 1-lot market order. The account is flat in between.
        start=due+MS100
        h2=execution(t,seg,seg[e],start)
        if h2<0:
            return Path(0,UNKNOWN,decision,-1,low,high,dd,-1,1)
        other=b[h2] if side==1 else a[h2]
        result=leg(t,b,a,b2,a2,seg,start,deadline,-side,1,other,cash,80,20,0)
    else:
        extra=a[h] if side==1 else b[h]
        result=leg(t,b,a,b2,a2,seg,due,deadline,side,2,paid+extra,0,80,20,0)
    return Path(result.cash,result.reason,result.trigger,result.end,min(low,result.low),
                max(high,result.high),max(dd,result.dd,high-result.low),result.arm,1)
