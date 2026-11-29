"""Wall-contact management with paired, after-cost targets and chronological one-account execution."""
from __future__ import annotations

import numpy as np
from numba import njit
from sklearn.ensemble import ExtraTreesRegressor

COST = .50
HORIZON = 9
END, CLOSE, HOLD, REVERSE = range(4)
NAMES = ("end","close","hold","reverse")


def _stop(slot, t, side):
    w = slot["upper"][t]-slot["lower"][t]
    return slot["lower"][t]-.1*w if side==1 else slot["upper"][t]+.1*w


def _width(slot, t):
    return max(.20, float(slot["upper"][t]-slot["lower"][t]))


def _state(slot, entry, t, side, stop, mask):
    close = slot["signal_close"][t]
    w = _width(slot,entry)
    # The open at t has not been reported yet. Only the old entry price is observed.
    return np.r_[slot["x"][t, mask],side,(t-entry)/9.,
                 side*(close-slot["opens"][entry])/w,side*(close-stop)/w,COST/w].astype("float32")


def _exit_index(slot, entry, start, side, stop):
    """Simple teacher continuation: hard protection, first later opposite touch, or timeout."""
    end = min(120,entry+HORIZON)
    for k in range(start+1,end+1):
        if not np.isfinite(slot["opens"][k]):
            return -1
        if k==end or not slot["valid"][k] or side*(slot["signal_close"][k]-stop)<=0 or slot["touch"][k]==-side:
            return k
    return end


def _leg(slot,t,side):
    if not np.isfinite(slot["opens"][t]):
        return np.nan
    k=_exit_index(slot,t,t,side,_stop(slot,t,side))
    if k<0:
        return np.nan
    return side*(slot["opens"][k]-slot["opens"][t])-COST


def _after_close(slot,t):
    for k in range(t+1,min(t+HORIZON,111)+1):
        if not slot["valid"][k]:
            break
        if slot["touch"][k]:
            return _leg(slot,k,slot["touch"][k])
    return 0.


def fit_manager(slots, feature_indices=None):
    """All arms use future bars only as targets. Cap density at three sampled entries per slot."""
    mask=None if feature_indices is None else np.asarray(feature_indices,dtype=int)
    xs,ys,ws=[],[],[]
    rng=np.random.default_rng(827)
    for slot in slots:
        if mask is None:
            mask=np.arange(slot["x"].shape[1],dtype=int)
        candidates=np.flatnonzero(slot["valid"][:112] & (slot["touch"][:112]!=0))
        if len(candidates)>3:
            candidates=np.sort(rng.choice(candidates,3,replace=False))
        rows=[]
        for entry in candidates:
            side=int(slot["touch"][entry])
            stop=_stop(slot,entry,side)
            if not np.isfinite(slot["opens"][entry]):
                continue
            for t in range(entry+1,min(entry+HORIZON,120)):
                if (not np.isfinite(slot["opens"][t]) or not slot["valid"][t]
                        or side*(slot["signal_close"][t]-stop)<=0):
                    break
                if not slot["touch"][t]:
                    continue
                k=_exit_index(slot,entry,t,side,stop)
                if k<0:
                    continue
                hold=side*(slot["opens"][k]-slot["opens"][t])
                # The fee on the open position is sunk under every choice.
                # Synthetic opposite direction is a teacher outcome even if illegal in this state.
                rev=_leg(slot,t,-side) if t<=111 else 0.
                value=[_after_close(slot,t),hold,rev]
                if np.isfinite(value).all():
                    rows.append((_state(slot,entry,t,side,stop,mask),np.asarray(value)/(1+_width(slot,t))))
        if rows:
            xs.extend(v[0] for v in rows)
            ys.extend(v[1] for v in rows)
            ws.extend([1/len(rows)]*len(rows))
    if not xs:
        raise ValueError("No observed management targets")
    model=ExtraTreesRegressor(n_estimators=16,max_depth=9,min_samples_leaf=48,max_features=.8,
                              random_state=827,n_jobs=3)
    model.fit(np.asarray(xs),np.asarray(ys),sample_weight=np.asarray(ws))
    # Pack the trained forest for fast scalar inference at irregular contact times.
    trees=[e.tree_ for e in model.estimators_]
    sizes=np.array([v.node_count for v in trees])
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    arrays=(starts,np.concatenate([v.children_left+p for v,p in zip(trees,starts)]),
            np.concatenate([v.children_right+p for v,p in zip(trees,starts)]),
            np.concatenate([v.feature for v in trees]),np.concatenate([v.threshold for v in trees]),
            np.concatenate([v.value[:,:,0] for v in trees]))
    np.testing.assert_allclose(_predict(arrays,xs[0]),model.predict(xs[0][None])[0])
    return dict(mask=mask,forest=arrays,training_rows=len(xs),trees=16)


@njit(cache=True)
def _predict(forest,x):
    starts,left,right,feature,threshold,value=forest
    sums=np.zeros(3)
    for root in starts:
        node=root
        while feature[node]>=0:
            node=left[node] if x[feature[node]]<=threshold[node] else right[node]
        sums+=value[node]
    return sums/len(starts)


def _choose(slot,t,entry,side,stop,manager):
    x=_state(slot,entry,t,side,stop,manager["mask"])
    values=np.r_[0.,_predict(manager["forest"],x)]
    if t>111 or slot["touch"][t]!=-side:
        values[REVERSE]=-np.inf
    return int(np.argmax(values))


def replay(slot,start_index,manager=None,mode="learned"):
    if mode not in ("hard","mechanical","learned"):
        raise ValueError("Unknown management mode")
    book=dict(net=0.,gross=0.,n=0,unknown=0,close=0,reverse=0,hold=0,end=0,end_reason="no_start",end_t=-1,trades=[],actions=[])
    if start_index is None or start_index<0:
        return book
    t=int(start_index)
    if t>111 or not slot["valid"][t] or not slot["touch"][t]:
        return book
    side=0
    free_until=t
    losses=0
    def unknown():
        book.update(unknown=1,net=np.nan,gross=np.nan,end_reason="unknown_open",end_t=t)
        return book
    def open_leg(tag):
        nonlocal side,entry,stop,center
        side=int(slot["touch"][t])
        entry=t
        stop=_stop(slot,t,side)
        center=.5*(slot["lower"][t]+slot["upper"][t])
        book["actions"].append(dict(t=t,action=tag))
    def close_leg(tag):
        nonlocal side,losses
        price=slot["opens"][t]
        paid=slot["opens"][entry]
        gross=side*(price-paid)
        net=gross-COST
        book["trades"].append(dict(entry=entry,exit=t,side=side,entry_price=paid,exit_price=price,
                                   stop=stop,gross=gross,net=net,reason=tag))
        book["n"]+=1
        book["net"]+=net
        book["gross"]+=gross
        losses=losses+1 if net<0 else 0
        side=0
    entry=-1
    stop=center=np.nan
    while t<=120:
        if side==0:
            if t>free_until or t>111 or not slot["valid"][t]:
                book["end_reason"]="idle_timeout" if t>free_until else ("entry_deadline" if t>111 else "invalid")
                break
            if slot["touch"][t]:
                if not np.isfinite(slot["opens"][t]):
                    return unknown()
                open_leg("enter")
            t+=1
            continue
        if not np.isfinite(slot["opens"][t]):
            return unknown()
        forced=None
        if t==120:
            forced="expiry"
        elif not slot["valid"][t]:
            forced="invalid"
        elif side*(slot["signal_close"][t]-stop)<=0:
            forced="stop"
        elif mode=="hard" and side*(slot["signal_close"][t]-center)>=0:
            forced="target"
        elif t-entry>=HORIZON:
            forced="timeout"
        if forced:
            close_leg(forced)
            book["actions"].append(dict(t=t,action=forced))
            if mode=="hard" or forced in ("invalid","expiry") or losses>=2:
                book["end_reason"]="loss_streak" if losses>=2 else forced
                break
            free_until=t+HORIZON
        elif mode!="hard" and slot["touch"][t]:
            if mode=="learned":
                decision=_choose(slot,t,entry,side,stop,manager)
            else:
                decision=REVERSE if t<=111 and slot["touch"][t]==-side else HOLD
            tag=NAMES[decision]
            book[tag]+=1
            if decision!=HOLD:
                close_leg(tag)
            book["actions"].append(dict(t=t,action=tag))
            if decision==END:
                book["end_reason"]="learned_end"
                break
            if decision==REVERSE:
                # The order to flip was committed before the open. Realized P&L from
                # that open cannot retrospectively veto its second half.
                open_leg("reverse_entry")
            elif decision==CLOSE:
                if losses>=2:
                    book["end_reason"]="loss_streak"
                    break
                free_until=t+HORIZON
        t+=1
    book["end_t"]=t
    return book

