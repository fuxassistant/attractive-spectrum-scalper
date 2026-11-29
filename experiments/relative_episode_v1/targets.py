"""Immutable native-mid future contracts; descriptive targets, not fills."""
from __future__ import annotations
import numpy as np
from numba import njit

NS=1_000_000_000


@njit(cache=True)
def scan_target(qt,qp,good,epochs,t,p0,extreme,anchor,side,horizon,coverage,maxgap):
    start=np.searchsorted(qt,t,side='right')-1
    deadline=t+horizon*NS
    if start<0 or not good[start] or t-qt[start]>maxgap or qp[start]!=p0:
        return False,-1,-1,0.,0.,0.,0.,0
    amplitude=abs(extreme-anchor)
    if amplitude<=0 or side not in (-1,1):
        return False,-1,-1,0.,0.,0.,0.,0
    epoch=epochs[start]; low=side*p0; high=side*p0; event=0; event_ns=-1
    last=start; seen=0
    for j in range(start+1,len(qt)):
        if qt[j]>deadline: break
        if not good[j] or epochs[j]!=epoch or qt[j]-qt[last]>maxgap:
            return False,-1,-1,0.,0.,0.,0.,seen
        value=side*qp[j]; low=min(low,value); high=max(high,value)
        if event==0:
            if 4*(side*p0-value)>=amplitude: event=1; event_ns=qt[j]
            elif 4*(value-side*extreme)>=amplitude: event=2; event_ns=qt[j]
        last=j; seen+=1
    if deadline>=coverage or deadline-qt[last]>maxgap:
        return False,-1,-1,0.,0.,0.,0.,seen
    depth=max(0.,(side*p0-low)/amplitude)
    extension=max(0.,(high-side*extreme)/amplitude)
    terminal=side*(qp[last]-p0)/amplitude
    duration=(event_ns-t)/NS if event else float(horizon)
    return True,event,event_ns,depth,extension,terminal,duration,seen


def target(quotes, origin, horizon, coverage, max_gap_seconds=30):
    arrays=quote_arrays(quotes)
    return target_from_arrays(arrays,origin,horizon,coverage,max_gap_seconds)


def quote_arrays(quotes):
    for name in ('available_ns','bid_nano','ask_nano','epoch'):
        if quotes[name].dtype.kind not in 'iu':raise TypeError(f'{name} must be integer')
    if (np.diff(quotes.available_ns.to_numpy(np.int64))<0).any():raise ValueError('Publication clock regressed')
    return (quotes.available_ns.to_numpy(np.int64),
        quotes.bid_nano.to_numpy(np.int64)+quotes.ask_nano.to_numpy(np.int64),
        (quotes.valid.to_numpy(bool)&quotes.epoch.ge(0).to_numpy()
         &quotes.bid_nano.gt(0).to_numpy()&quotes.ask_nano.gt(quotes.bid_nano).to_numpy()),
        quotes.epoch.to_numpy(np.int64))


def target_from_arrays(arrays,origin,horizon,coverage,max_gap_seconds=30):
    from .loss import encode_outcome
    for name in ('t_ns','price2','extreme2','anchor2'):
        if not isinstance(origin[name],(int,np.integer)) or isinstance(origin[name],(bool,np.bool_)):
            raise TypeError(f'{name} must be exact integer')
    if not isinstance(horizon,(int,np.integer)) or horizon<=0:raise ValueError('Positive integer horizon required')
    t=int(origin['t_ns']); side=int(origin['side'])
    known,event,event_ns,d,u,terminal,seconds,n=scan_target(*arrays,t,int(origin['price2']),
        int(origin['extreme2']),int(origin['anchor2']),side,int(horizon),int(coverage),int(max_gap_seconds*NS))
    result={'known':bool(known),'event':['NONE','DEEP','EXTEND'][event] if known else 'UNKNOWN',
        'event_ns':int(event_ns),'depth':float(d) if known else np.nan,
        'extension':float(u) if known else np.nan,'terminal':float(terminal) if known else np.nan,
        'event_seconds':float(seconds) if known else np.nan,'native_updates':int(n),
        'horizon':int(horizon),'release_ns':t+int(horizon)*NS,'state_index':-1,
        'depth_bin':-1,'extension_bin':-1,'time_bin':-1}
    if known:
        db=int(np.searchsorted([.25,.75,1.5],d,side='right'))
        ub=int(np.searchsorted([.25,.75,1.5],u,side='right'))
        tb=min(2,int(np.searchsorted([.2,.6],seconds/horizon,side='right'))) if event else -1
        result.update(depth_bin=db,extension_bin=ub,time_bin=tb,
            state_index=encode_outcome(result['event'],tb,db,ub))
    return result
