"""One-unit counterfactuals at marketable BBO. Future columns never enter the map."""
import numpy as np
from numba import njit

from .prepare import NS

HORIZONS = (540,1800,3600,5400)
LATENCY = 100_000_000


@njit(cache=True)
def scan(t, b, a, changes, start, end, deadline, side, target, stop, wide):
    entry = a[start] if side==1 else b[start]
    best,worst,peak,giveback = 0.,0.,0.,0.
    pre_risk,pre_dd = np.nan,np.nan
    hits = np.full(3,-1,np.int64)
    lo = np.searchsorted(changes,start,side="right")
    hi = np.searchsorted(changes,end,side="right")
    for k in range(lo-1,hi):
        j = start if k==lo-1 else changes[k]
        if t[j]>=deadline:
            break
        mark = b[j] if side==1 else a[j]
        net = (mark-entry)*side
        best,worst = max(best,net),min(worst,net)
        peak = max(peak,net)
        giveback = max(giveback,peak-net)
        if hits[0]<0 and (mark-target)*side>=-1e-8:
            hits[0],pre_risk,pre_dd = j,-worst,giveback
        if hits[1]<0 and (mark-stop)*side<=1e-8:
            hits[1] = j
        if hits[2]<0 and (mark-wide)*side<=1e-8:
            hits[2] = j
    return hits,best,-worst,giveback,pre_risk,pre_dd


def trace(t,b,a,decision,side,target,stop,wide,horizon,changes=None):
    missing = dict(touch=np.nan,pre_mae=np.nan,pre_dd=np.nan,mae=np.nan,mfe=np.nan,
                   dd=np.nan,complete=False,entry_ns=-1,entry_px=np.nan,hit_ns=-1,
                   base_kind="unknown",wide_kind="unknown",base_cash=np.nan,wide_cash=np.nan,
                   base_exit_ns=-1,wide_exit_ns=-1,base_exit_px=np.nan,wide_exit_px=np.nan)
    start = t.searchsorted(decision+LATENCY)
    if start>=len(t) or t[start]-decision>NS:
        return missing
    entry = a[start] if side==1 else b[start]
    out = dict(missing,entry_ns=t[start],entry_px=entry)
    deadline = t[start]+horizon*NS
    timer = t.searchsorted(deadline)
    complete = timer<len(t)
    timer_fill = complete and t[timer]-deadline<=NS
    end = min(len(t)-1,timer)
    if changes is None:
        changes = np.r_[0,np.flatnonzero((np.diff(b)!=0)|(np.diff(a)!=0))+1]
    hits,best,loss,dd,risk,pre_dd = scan(t,b,a,changes,start,end,deadline,
                                        side,target,stop,wide)
    if complete:
        # The marked path is observable independently of the later timer fill.
        last = t.searchsorted(deadline,side="right")-1
        terminal = ((b[last] if side==1 else a[last])-entry)*side
        loss = max(loss,-terminal)
        dd = max(dd,best-terminal)
        out.update(complete=True,mfe=max(best,terminal),mae=loss,dd=dd)
    if hits[0]>=0:
        out.update(touch=1.,pre_mae=risk,pre_dd=pre_dd,hit_ns=t[hits[0]])
    elif complete:
        out.update(touch=0.,pre_mae=loss,pre_dd=dd)
    for name,barrier in zip(("base","wide"),hits[1:]):
        choices = [(v,k) for v,k in ((hits[0],"target"),(barrier,"stop")) if v>=0]
        if choices:
            j,kind = min(choices)
            fill = t.searchsorted(t[j]+LATENCY)
            # A previously scheduled timer still closes a pending exit.
            if complete and t[j]+LATENCY>=deadline:
                if not timer_fill:
                    continue
                fill,kind = timer,"timer"
            if fill>=len(t) or (kind!="timer" and t[fill]-t[j]>NS):
                continue
        elif timer_fill:
            fill,kind = timer,"timer"
        else:
            continue
        px = b[fill] if side==1 else a[fill]
        out.update({name+"_cash":(px-entry)*side,name+"_kind":kind,
                    name+"_exit_ns":t[fill],name+"_exit_px":px})
    return out
