"""Live stop proposals on elapsed-time clocks, with exact price-change and latency events."""
import itertools
import numpy as np
import pandas as pd
from numba import njit

NS=1_000_000_000
TYPES=["unmanaged","peak_width","fraction_locked","recent_extreme","stall_then_protect","two_waves","volatility_width"]
FIELDS=["kind","activation_r","distance","clock_s","window_s","floor_r"]
RESULT=["known","net","mae","giveback","hold_s","amendments","reason","stop_ticks"]


def rule_menu():
    specs=[(0,0.,0.,5,10,-1.)]
    for kind in range(1,len(TYPES)):
        distances=([.25,.5,.75] if kind==2 else [.35,.65,1.,1.4])
        windows=[5,15,30] if kind in (3,4,6) else [15]
        for a,d,clock,window,floor in itertools.product([.35,.75,1.25],distances,[2,10],windows,[-1.,0.]):
            specs.append((kind,a,d,clock,window,floor))
    df=pd.DataFrame(specs,columns=FIELDS)
    df["family"]=df.kind.map(dict(enumerate(TYPES)))
    df["rule_id"]=df.index
    return df


@njit(cache=True)
def _run(t,marks,support,endtime,risk,stop,target,rule,latency,fee):
    # Prices are in signed ticks from actual fill; positive is favorable for either side.
    kind=int(rule[0])
    activation=rule[1]*risk
    distance=rule[2]
    cadence=int(rule[3]*NS)
    window=int(rule[4]*NS)
    floor=rule[5]*risk
    clock=0
    cur=0
    peak=0.
    trough=0.
    maxdd=0.
    minp=0.
    peakt=0
    wave_ready=False
    decision=cadence if kind else endtime+1
    amend_at=endtime+1
    pending_stop=stop
    changes=0
    exit_at=endtime
    pending_exit=False
    reason=7
    while True:
        px=marks[cur]
        if px>peak:
            peak=px
            peakt=clock
            trough=px
        else:
            trough=min(trough,px)
        if peak-trough>=.30*risk and px-trough>=.20*risk:
            wave_ready=True
        minp=min(minp,px)
        maxdd=max(maxdd,peak-px)
        if clock==exit_at:
            return 1.,(px-fee)/10.,-minp/10.,maxdd/10.,clock/NS,float(changes),float(reason),float(stop)
        if not pending_exit:
            trigger=3 if px>=target else (12 if changes else 4) if px<=stop else -1
            if trigger>=0:
                pending_exit=True
                amend_at=endtime+1
                if clock+latency<exit_at:
                    exit_at=clock+latency
                    reason=trigger
            elif clock==amend_at:
                if pending_stop<=px-1 and pending_stop>stop:
                    stop=pending_stop
                    changes+=1
                amend_at=endtime+1
        if clock==decision:
            decision+=cadence
            if not pending_exit and amend_at>endtime and peak-fee>=activation:
                proposed=peak-distance*risk
                allowed=True
                if kind==2:
                    proposed=fee+distance*(peak-fee)
                elif kind==4:
                    allowed=clock-peakt>=window
                elif kind==5:
                    allowed=wave_ready
                elif kind==3 or kind==6:
                    i=max(0,np.searchsorted(t,max(0,clock-window),side="right")-1)
                    low=marks[i]
                    high=marks[i]
                    for j in range(i+1,cur+1):
                        low=min(low,marks[j])
                        high=max(high,marks[j])
                    proposed=(low-distance*risk if kind==3 else
                              peak-max(.25*risk,min(1.5*risk,distance*(high-low))))
                if rule[5]>=0:
                    proposed=max(proposed,fee+floor)
                new=int(np.ceil(proposed-1e-9))
                # A crossed candidate is rejected, never submitted for a fictitious historical fill.
                if allowed and stop<new<=px-1:
                    pending_stop=new
                    amend_at=clock+latency
        nextclock=min(exit_at,amend_at,decision)
        if cur+1<len(t):
            nextclock=min(nextclock,t[cur+1])
        if nextclock>support:
            return 0.,np.nan,np.nan,np.nan,np.nan,float(changes),9.,float(stop)
        if cur+1<len(t) and nextclock==t[cur+1]:
            cur+=1
        clock=nextclock


@njit(cache=True)
def run_rules(t,marks,support,risk,stop,target,rules,latency_ns=100_000_000,fee_ticks=3.):
    out=np.empty((len(rules),8),dtype=np.float64)
    for k in range(len(rules)):
        out[k]=_run(t,marks,support,540*NS,risk,stop,target,rules[k],latency_ns,fee_ticks)
    return out
