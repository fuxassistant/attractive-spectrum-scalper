"""Replay one bounded GC campaign at each previously observed POI onset."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.poi_range_ssl.data import OUT as RANGE
from experiments.poi_range_ssl.execution import GAME
from experiments.poi_route_risk.prepare import CACHE, NS, ROOT, quotes


OUT = Path("research_results/poi_persistence")
RULES = ("one_shot","immediate_same_1","immediate_same_2","immediate_flip_1",
         "semantic_1","semantic_2","signal_same_1","signal_flip_1",
         "reclaim_only_1","acceptance_only_1","add_confirmed_1")
EPS = 1.e-8


def confirmed_signal(t, price, valid, after, end, wall, side, margin, allow_outward=True):
    """First public three-second confirmation, with no inference across missing evidence."""
    previous = after//NS*NS
    run, last = 0, 0
    for i in range(t.searchsorted(after,"right"), t.searchsorted(end,"right")):
        if t[i]-previous != NS or not valid[i] or not np.isfinite(price[i]):
            return "unknown", int(min(t[i],previous+NS))
        previous = int(t[i])
        distance = side*(price[i]-wall)
        state = 1 if distance>=margin-EPS else -1 if allow_outward and distance<=-margin+EPS else 0
        run = run+1 if state and state==last else int(bool(state))
        last = state
        if run==3:
            return ("reclaim" if state==1 else "acceptance"), previous
    if previous < end//NS*NS:
        return "unknown", previous+NS
    return "no_signal", int(end)


def risk_qty(requested,risk,settled):
    return max(0,min(requested,int(np.floor((3*risk+settled+EPS)/risk))))


def bracket(t,mark,active,stop,target,side,deadline,lat):
    """Replicates the initial game's market exit and exposes its public trigger."""
    first=t.searchsorted(active,"right")-1
    if first<0 or t[-1]<active:
        return "unknown",-1,-1,np.nan
    last=t.searchsorted(deadline)
    path=mark[first:last]
    hits=np.flatnonzero(((path-stop)*side<=EPS)|((path-target)*side>=-EPS))
    reason,trigger,due="timer",deadline,deadline
    if len(hits):
        k=first+hits[0]
        when=max(int(t[k]),active)
        if when+lat<deadline:
            reason="stop" if (mark[k]-stop)*side<=EPS else "target"
            trigger,due=when,when+lat
    k=t.searchsorted(due)
    if k==len(t) or t[k]-trigger>NS:
        return "unknown",int(trigger),-1,np.nan
    return reason,int(trigger),int(k),float(mark[k])


@dataclass
class Book:
    t: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bidsize: np.ndarray
    asksize: np.ndarray

    def touch(self,side):
        return (self.ask,self.asksize) if side==1 else (self.bid,self.bidsize)


def native(source):
    t,bid,ask,seg,_=quotes(source)
    q=pq.read_table(ROOT/"market"/source["key"]/"quotes.parquet",
                    columns=["available_ns","bid_size","ask_size"],use_threads=False)
    raw=q["available_ns"].to_numpy()
    ix=np.r_[np.flatnonzero(raw[:-1]!=raw[1:]),len(raw)-1]
    np.testing.assert_array_equal(t,raw[ix])
    return Book(t,bid/NS,ask/NS,q["bid_size"].to_numpy()[ix],q["ask_size"].to_numpy()[ix]),seg


def base_record(r,risk):
    return dict(date=r.date,split=r.split,episode_id=r.episode_id,visit_ns=r.visit_ns,
        selected=r.selected,eligible=r.eligible,latency_ms=r.latency_ms,side=r.side,fill_ns=r.fill_ns,
        paid=r.paid,low=r.low,high=r.high,width=r.width,spread=r.spread,risk=risk,budget=3*risk,
        initial_reason=r.reason,initial_pnl=r.pnl,initial_end_ns=r.exit_ns,initial_exit_px=r.exit_px,
        initial_trigger_ns=-1,initial_state=r.status,signal="not_applicable",decision_ns=-1,
        action="wait",action_side=0,qty=0,requested_qty=0,entry_ns=-1,entry_px=np.nan,
        action_exit_ns=-1,exit_px=np.nan,exit_ns=r.exit_ns,pnl=r.pnl,
        incremental_pnl=0. if np.isfinite(r.pnl) else np.nan,min_mark=np.nan,
        planned_loss=np.nan,trigger_px=np.nan,goal_px=np.nan,reason=r.reason,
        visible_entry_qty=-1,visible_exit_qty=-1)


def unknown(rec,reason,at):
    rec.update(reason=reason,exit_ns=int(at),pnl=np.nan,incremental_pnl=np.nan,min_mark=np.nan)
    return rec


def retry(rec,book,side,requested,when,deadline,lat):
    rec.update(action="retry" if side==rec["side"] else "flip",action_side=side,requested_qty=requested)
    qty=risk_qty(requested,rec["risk"],rec["initial_pnl"])
    if not qty or when+2*lat>=deadline:
        rec.update(action="wait",reason="budget" if not qty else "deadline",exit_ns=when)
        return rec
    idx=book.t.searchsorted(when+lat)
    if idx==len(book.t) or book.t[idx]-when>NS:
        return unknown(rec,"entry_support",when+lat)
    prices,sizes=book.touch(side)
    entry=int(book.t[idx])
    if entry+lat>=deadline:
        # Precommitted IOC time-in-force ends before there is time for protection.
        rec.update(action="wait",reason="expired",exit_ns=min(entry,deadline))
        return rec
    paid=float(prices[idx])
    rec.update(entry_ns=entry,visible_entry_qty=int(sizes[idx]))
    if sizes[idx]<qty:
        return unknown(rec,"entry_depth",entry)
    risk=rec["risk"]
    mark,depth=book.touch(-side)
    stop,goal=paid-side*risk,paid+side*2*risk
    rec.update(qty=qty,entry_px=paid,planned_loss=-rec["initial_pnl"]+qty*risk,
               trigger_px=stop,goal_px=goal)
    reason,_,k,px=bracket(book.t,mark,entry+lat,stop,goal,side,deadline,lat)
    if k<0:
        return unknown(rec,"exit_support",min(deadline,int(book.t[-1])))
    end=int(book.t[k])
    rec["visible_exit_qty"]=int(depth[k])
    if depth[k]<qty:
        return unknown(rec,"exit_depth",end)
    delta=qty*side*(px-paid)
    worst=rec["initial_pnl"]+qty*np.min(side*(mark[idx:k+1]-paid))
    rec.update(reason=reason,action_exit_ns=end,exit_ns=end,exit_px=px,incremental_pnl=delta,
               pnl=rec["initial_pnl"]+delta,min_mark=min(rec["min_mark"],worst))
    return rec


def add(rec,book,decision,deadline,lat):
    """One IOC bounded by the original shared stop, then close on original trigger."""
    side=rec["side"];risk=rec["risk"];wall=rec["paid"]
    stop=wall-side*risk
    limit=stop+side*2*risk
    rec.update(signal="add_progress",decision_ns=decision,requested_qty=1,
               action_side=side,trigger_px=stop,goal_px=rec["high"] if side==1 else rec["low"])
    if decision+2*lat>=deadline:
        rec.update(reason="deadline")
        return rec
    idx=book.t.searchsorted(decision+lat)
    if idx==len(book.t) or book.t[idx]-decision>NS:
        return unknown(rec,"add_support",decision+lat)
    price,size=book.touch(side)
    paid=float(price[idx]);start=int(book.t[idx])
    if start+lat>=deadline or side*(paid-limit)>EPS:
        rec.update(reason="add_price_cap" if start+lat<deadline else "deadline")
        return rec
    rec.update(action="add",entry_ns=start,qty=1,entry_px=paid,visible_entry_qty=int(size[idx]),
               planned_loss=risk+side*(paid-stop))
    if size[idx]<1:
        return unknown(rec,"entry_depth",start)
    # If parent stop fires during transit, the add is still filled and liquidated;
    # it cannot be retrospectively cancelled. The stop signal is latched for the add.
    trigger=rec["initial_trigger_ns"]
    due=deadline if rec["initial_reason"]=="timer" else min(deadline,max(trigger,start)+lat)
    k=book.t.searchsorted(due)
    if k==len(book.t) or book.t[k]-due>NS-lat:
        return unknown(rec,"exit_support",due)
    mark,depth=book.touch(-side)
    end=int(book.t[k]);px=float(mark[k])
    original_end=rec["initial_end_ns"]
    needed=2 if end==original_end else 1
    rec["visible_exit_qty"]=int(depth[k])
    if depth[k]<needed:
        return unknown(rec,"exit_depth",end)
    first=book.t.searchsorted(rec["fill_ns"])
    path=mark[first:k+1]; clocks=book.t[first:k+1]
    original=np.where(clocks<=original_end,side*(path-wall),rec["initial_pnl"])
    addon=np.where(clocks>=start,side*(path-paid),0.)
    delta=side*(px-paid)
    rec.update(reason=rec["initial_reason"],action_exit_ns=end,exit_ns=max(end,original_end),exit_px=px,
        incremental_pnl=delta,pnl=rec["initial_pnl"]+delta,min_mark=min(0.,float((original+addon).min())))
    return rec


def campaign(r,market,groups,s):
    risk=max(.30,.5*r.width)
    base=base_record(r,risk)
    lo=market.t.searchsorted(r.visit_ns,"right")-1
    hi=market.t.searchsorted(min(r.support_end_ns,r.visit_ns+GAME+NS),"right")
    book=Book(*(getattr(market,k)[lo:hi] for k in ("t","bid","ask","bidsize","asksize")))
    assert lo>=0 and np.all(groups[lo:hi]==r.seg)
    lat=r.latency_ms*1_000_000
    deadline=r.visit_ns+GAME
    if np.isfinite(r.pnl):
        base["min_mark"]=0.
        if r.fill_ns>=0:
            mark,_=book.touch(-r.side)
            i=book.t.searchsorted(r.fill_ns)
            k=book.t.searchsorted(r.exit_ns)
            assert k<len(book.t) and book.t[k]==r.exit_ns
            base["min_mark"]=min(0.,r.pnl,float(np.min(r.side*(mark[i:k+1]-r.paid))))
            if r.status=="single":
                goal=r.high if r.side==1 else r.low
                reason,trigger,j,price=bracket(book.t,mark,r.fill_ns+lat,r.paid-r.side*risk,
                                              goal,r.side,deadline,lat)
                assert (reason,j,price)==(r.reason,k,r.exit_px)
                base["initial_trigger_ns"]=trigger
    def signal(after,end,price,margin,outward):
        a=s.t.searchsorted(after,"right");b=s.t.searchsorted(end,"right")
        # Restrict validity to the native admission segment and the original game support.
        valid=(s.seg[a:b]==r.seg)&(s.t[a:b]<=r.support_end_ns)
        tag,when=confirmed_signal(s.t[a:b],price[a:b],valid,after,end,r.paid,r.side,margin,outward)
        if tag=="no_signal" and end>r.support_end_ns:
            return "unknown",int(r.support_end_ns+1)
        return tag,when
    post=("not_applicable",-1)
    add_signal=("not_applicable",-1)
    if r.reason=="stop":
        end=min(deadline-2*lat,r.exit_ns+60*NS)
        if end>r.exit_ns:
            post=signal(r.exit_ns,end,s.mid,max(.10,.15*r.width),True)
        else:
            post=("no_signal",int(r.exit_ns))
    if r.status=="single" and np.isfinite(r.pnl):
        start=r.fill_ns+lat
        end=min(deadline-2*lat,base["initial_trigger_ns"]-1)
        if end>start:
            add_signal=signal(start,end,s.bid if r.side==1 else s.ask,.5*risk,False)
    rows=[]
    for rule in RULES:
        rec=dict(base,rule=rule)
        if rule=="add_confirmed_1":
            tag,when=add_signal
            if tag=="unknown":
                rec=unknown(rec,"signal_support",when)
            elif tag=="reclaim":
                rec=add(rec,book,when,deadline,lat)
            elif tag=="no_signal":
                rec.update(signal=tag,reason="no_add")
        elif r.reason=="stop" and rule!="one_shot":
            tag,when=("immediate",int(r.exit_ns)) if rule.startswith("immediate") else post
            rec.update(signal=tag,decision_ns=when,exit_ns=when)
            actionable=tag in ("immediate","acceptance","reclaim")
            if tag=="unknown":
                rec=unknown(rec,"signal_support",when)
            elif not actionable or (rule=="reclaim_only_1" and tag!="reclaim") or (
                    rule=="acceptance_only_1" and tag!="acceptance"):
                rec.update(reason="no_signal" if not actionable else "abstain")
            else:
                flip=("flip" in rule or rule=="acceptance_only_1" or
                      (rule.startswith("semantic") and tag=="acceptance"))
                rec=retry(rec,book, -r.side if flip else r.side,int(rule[-1]),when,deadline,lat)
        if np.isfinite(rec["planned_loss"]):
            assert rec["planned_loss"]<=rec["budget"]+EPS
        rows.append(rec)
    return rows


@dataclass
class Seconds:
    t: np.ndarray
    seg: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    mid: np.ndarray


def main():
    sources={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    fills=pd.read_parquet(RANGE/"fills.parquet")
    records=[]
    for date,rows in fills.groupby("date"):
        book,groups=native(sources[date])
        frame=pd.read_parquet(CACHE/date/"seconds.parquet",columns=["t","seg","bid","ask"])
        clock,seg,bid,ask=(frame[k].to_numpy() for k in ("t","seg","bid","ask"))
        sec=Seconds(clock,seg,bid,ask,(bid+ask)/2)
        for r in rows.itertuples():
            records.extend(campaign(r,book,groups,sec))
    out=pd.DataFrame(records)
    assert len(out)==len(fills)*len(RULES) and not out.duplicated(["episode_id","latency_ms","rule"]).any()
    OUT.mkdir(parents=True,exist_ok=True)
    file=OUT/"paths.parquet"
    tmp=file.with_suffix(".partial")
    out.to_parquet(tmp,index=False)
    tmp.replace(file)
    print("Completed",len(out),"paths on",out.date.nunique(),"dates")


if __name__=="__main__":
    main()
