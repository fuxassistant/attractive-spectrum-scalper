"""Four-outcome native first passage and separately supported horizon marks."""
import numpy as np
from numba import njit

NS=10**9
LABELS=('TIMEOUT','UP_FIRST','DOWN_FIRST','UNKNOWN')


@njit(cache=True)
def _scan(t,p,good,epoch,origins,distance,horizon,age,coverage):
    # label, event ns, index; close known, close delta, max positive, min negative
    output=np.zeros((len(origins),7),np.int64)
    for n in range(len(origins)):
        start=origins[n];end=t[start]+horizon;base=p[start];last=start
        label=0;at=end;idx=-1;known=True;upper=0;lower=0
        if not good[start]:
            output[n,0]=3;output[n,1]=t[start];output[n,2]=start
            continue
        j=start+1
        while True:
            nxt=t[j] if j<len(t) else np.iinfo(np.int64).max
            boundary=min(nxt,end,coverage)
            if t[last]+age<=boundary:
                known=False
                if label==0:label=3;at=t[last]+age;idx=-1
                break
            if coverage<min(nxt,end):
                known=False
                if label==0:label=3;at=coverage;idx=-1
                break
            if nxt>end:break
            if not good[j] or epoch[j]!=epoch[start]:
                known=False
                if label==0:label=3;at=t[j];idx=j
                break
            delta=p[j]-base;upper=max(upper,delta);lower=min(lower,delta)
            if label==0 and (delta>=distance or delta<=-distance):
                label=1 if delta>=distance else 2;at=t[j];idx=j
            last=j;j+=1
        output[n,0]=label;output[n,1]=at;output[n,2]=idx;output[n,3]=int(known)
        output[n,4]=p[last]-base;output[n,5]=upper;output[n,6]=lower
    return output


def races(q,origins,*,distance_ticks=20,horizon_seconds=120,max_age_seconds=30,coverage_end_ns=None):
    t=q.available_ns.to_numpy(np.int64);p=q.bid_nano.to_numpy(np.int64)
    if np.any(np.diff(t)<0):raise ValueError('Unordered tape')
    ix=np.asarray(origins,np.int64)
    if np.any(ix<0) or np.any(ix>=len(t)):raise ValueError('Origin outside tape')
    if distance_ticks<=0 or int(distance_ticks)!=distance_ticks or horizon_seconds<=0 or max_age_seconds<=0:
        raise ValueError('Positive geometry and clocks required')
    good=q.valid.to_numpy(bool)&(p>0)&(q.ask_nano.to_numpy(np.int64)>p)
    coverage=int(t[-1]) if coverage_end_ns is None else int(coverage_end_ns)
    out=_scan(t,p,good,q.epoch.to_numpy(np.int64),ix,int(distance_ticks)*100_000_000,
              round(horizon_seconds*NS),round(max_age_seconds*NS),coverage)
    return dict(label=out[:,0],event_ns=out[:,1],event_index=out[:,2],horizon_known=out[:,3].astype(bool),
                close_delta=out[:,4]/NS,mfe=out[:,5]/NS,mae=out[:,6]/NS,
                label_available_ns=t[ix]+round(horizon_seconds*NS))
