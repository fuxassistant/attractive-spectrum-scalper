"""Causal reversal landmarks and multi-entry execution on native GC quotes."""
import numpy as np
from numba import njit
from experiments.landmark_level_routes.paths import LAT, NS, index_at

NAMES=("depth","turn1","turn2","stall","restart")


@njit(nogil=True)
def detect(t,z,seg,start,end,origin,radius):
    """z is outward signed USD from the frozen POI. Return first decision of each type."""
    indices=np.full(5,-1,np.int64)
    peaks=np.full(5,np.nan)
    elapsed=np.full(5,np.nan)
    efficiency=np.full(5,np.nan)
    peak=-1.
    peak_time=origin
    brick=travel=0.
    first_z=first_peak=stall_z=np.nan
    first_time=-1
    stall_possible=True
    for j in range(start,end):
        if seg[j]!=seg[start] or z[j]<=.5+1e-8:
            break
        now=max(origin,t[j])
        if indices[0]<0 and z[j]<radius-1e-8:
            continue
        if z[j]>peak+1e-8:
            peak=z[j]
            peak_time=now
            brick=peak
            travel=0.
        steps=np.floor((abs(z[j]-brick)+1e-8)/.5)
        if steps:
            travel+=steps*.5
            brick+=np.sign(z[j]-brick)*steps*.5
        recovered=peak-z[j]
        stage=np.zeros(5,np.bool_)
        stage[0]=indices[0]<0
        stage[1]=recovered>=1.-1e-8
        stage[2]=recovered>=2.-1e-8
        if stage[1] and indices[1]<0:
            first_time,first_z,first_peak=now,z[j],peak
        if first_time>=0 and (z[j]<first_z-1.+1e-8 or z[j]>first_peak+1e-8):
            stall_possible=False
        if first_time>=0 and now>=first_time+30*NS and indices[3]<0 and stall_possible:
            stage[3]=abs(z[j]-first_z)<=.5+1e-8
            stall_possible=False
            if stage[3]:
                stall_z=z[j]
        if indices[3]>=0 and z[j]<=stall_z-1.+1e-8:
            stage[4]=True
        if indices[3]>=0 and z[j]>first_peak+1e-8:
            stall_z=np.nan
        for k in range(5):
            if stage[k] and indices[k]<0:
                indices[k]=j
                peaks[k]=peak
                elapsed[k]=(now-peak_time)/NS
                efficiency[k]=min(1.,recovered/max(travel,.5))
    return indices,peaks,elapsed,efficiency


@njit(nogil=True)
def runner(data,signal,side,deadline,stop,target,gap):
    """After executable lip, trail the liquidation high-water mark; no fixed take."""
    raw,t,b,a,seg=data
    fill=signal+LAT
    i=index_at(raw,t,seg,fill)
    start=index_at(raw,t,seg,signal)
    if min(i,start)<0 or seg[i]!=seg[start] or fill>=deadline:
        return -1,np.nan,-1,-1,np.nan,-1
    paid=(a[i] if side>0 else b[i])/10.
    barrier=side*stop
    top=-np.inf
    trigger=deadline
    reason=0
    for j in range(i,np.searchsorted(t,deadline,"left")):
        if seg[j]!=seg[i]:
            return fill,paid,-1,-1,np.nan,-1
        px=side*(b[j] if side>0 else a[j])/10.
        if px<=barrier+1e-8:
            trigger=max(fill,t[j])
            reason=2 if top>=side*target-1e-8 else 1
            break
        top=max(top,px)
        if top>=side*target-1e-8:
            barrier=max(barrier,side*paid,top-gap)
    end=trigger+LAT
    ix=index_at(raw,t,seg,end)
    if ix<i or seg[ix]!=seg[i]:
        return fill,paid,trigger,-1,np.nan,-1
    return fill,paid,trigger,end,(b[ix] if side>0 else a[ix])/10.,reason


@njit(nogil=True)
def basket(data,signal,trigger,end,side,paid,out,ladder):
    """One order in flight at a time. No additional order on an exit trigger."""
    if not np.isfinite(out):
        return 0,np.nan
    raw,t,b,a,seg=data
    ready=signal+LAT
    i=index_at(raw,t,seg,ready)
    cash=side*(out-paid)
    legs=1
    for j in range(i,np.searchsorted(t,trigger,"left")):
        now=max(signal+LAT,t[j])
        if now<ready or now>=trigger:
            continue
        mark=(b[j] if side>0 else a[j])/10.
        if ladder*side*(mark-paid)<legs-1e-8:
            continue
        ready=now+LAT
        k=index_at(raw,t,seg,ready)
        if k<i or seg[k]!=seg[i] or ready>end:
            return legs,np.nan
        px=(a[k] if side>0 else b[k])/10.
        cash+=2**legs*side*(out-px)
        legs+=1
        if legs==3:
            break
    return legs,cash


@njit(nogil=True)
def extension(t,z,seg,start,end,complete):
    """Continuation after actual mid contact before returning to +2 on original side."""
    observed=0.
    for j in range(start,end):
        if seg[j]!=seg[start]:
            return observed,False
        if z[j]>=2.-1e-8:
            return observed,True
        observed=max(observed,-z[j])
    return observed,complete
