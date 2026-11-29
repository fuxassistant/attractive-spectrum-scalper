"""Paired stop-to-entry amendment and conditional one-unit add at the same causal signal."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.poi_range_ssl.execution import GAME
from experiments.poi_route_risk.prepare import CACHE, NS, ROOT
from spectrum.market.queue import capture_tapes
from .depth import reconstruct
from .evaluate import account, differences
from .replay import Book, EPS, OUT, RANGE, bracket, confirmed_signal, native


def add_allowed(side,first,goal,paid,risk):
    marginal_risk=side*(paid-first)
    return (marginal_risk>EPS and side*(goal-paid)+EPS>=marginal_risk
            and marginal_risk<=3*risk+EPS)


def amendment(book,side,first,goal,risk,active,decision,deadline,lat):
    """Atomic command checks original protection before amending and attempting the IOC."""
    t=book.t
    mark,close_depth=book.touch(-side)
    price,open_depth=book.touch(side)
    j=t.searchsorted(decision+lat)
    result=dict(state="arrival_support",added=False,first_cash=np.nan,combined_cash=np.nan,
                activation=-1,entry_px=np.nan,entry_size=0,exit_size=0,goal=goal,exit_idx=-1,
                exit_px=np.nan,new_reason="unknown",trigger_ns=-1)
    if j>=len(t) or t[j]-decision>NS:
        return result
    start=int(t[j])
    result["activation"]=start
    # Only examine quotes already published on receipt of the linked command.
    k=t.searchsorted(active,"right")-1
    old_path=mark[k:j+1]
    touched=(side*(old_path-(first-side*risk))<=EPS)|(side*(goal-old_path)<=EPS)
    if k<0 or start+lat>=deadline or touched.any():
        result["state"]="old_trigger" if touched.any() else "deadline"
        return result
    paid=float(price[j])
    alive_at_amend=side*(mark[j]-first)>EPS
    allowed=alive_at_amend and add_allowed(side,first,goal,paid,risk)
    added=allowed and open_depth[j]>=1
    reason,trigger,end,px=bracket(t,mark,start,first,goal,side,deadline,lat)
    state="add" if added else ("stop_on_arrival" if not alive_at_amend else "room_veto")
    if allowed and not added:
        state="ioc_depth_reject"
    result.update(state=state,added=bool(added),entry_px=paid,entry_size=int(open_depth[j]),
                  exit_idx=end,exit_px=px,new_reason=reason,trigger_ns=trigger)
    if end<0 or close_depth[end]<1:
        result["state"]="exit_support"
        return result
    first_cash=side*(px-first)
    combined=first_cash+(side*(px-paid) if added else 0.)
    if added and close_depth[end]<2:
        result["state"]="exit_depth"
        combined=np.nan
    result.update(first_cash=first_cash,combined_cash=combined,exit_size=int(close_depth[end]))
    return result


def alternatives(row,market,seg,seconds):
    first=row.to_dict()
    pair=[dict(first,rule="tight_only"),dict(first,rule="tight_add")]
    for rec in pair:
        rec.update(amended=False,outcome="no_initial_inventory",activation=-1,proposed_qty=0)
    if row.initial_state!="single" or row.side==0 or row.fill_ns<0:
        return pair
    lat=int(row.latency_ms)*1_000_000
    active=row.fill_ns+lat
    deadline=row.visit_ns+GAME
    lo=market.t.searchsorted(row.visit_ns,"right")-1
    hi=market.t.searchsorted(min(row.support_end_ns,deadline+NS),"right")
    assert lo>=0 and np.all(seg[lo:hi]==row.seg)
    book=Book(*(getattr(market,name)[lo:hi] for name in ("t","bid","ask","bidsize","asksize")))
    mark,_=book.touch(-row.side)
    goal=row.high if row.side==1 else row.low
    old_reason,old_trigger,_,_=bracket(book.t,mark,active,row.paid-row.side*row.risk,
                                      goal,row.side,deadline,lat)
    if row.initial_trigger_ns>=0:
        assert old_trigger==row.initial_trigger_ns and old_reason==row.initial_reason
    end=min(deadline-2*lat,old_trigger-1 if old_trigger>0 else deadline-2*lat)
    if end<=active:
        return pair
    t,bid,ask,groups=seconds
    a=t.searchsorted(active,"right")
    b=t.searchsorted(end,"right")
    prices=(bid if row.side==1 else ask)[a:b]
    valid=(groups[a:b]==row.seg)&(t[a:b]<=row.support_end_ns)
    tag,cut=confirmed_signal(t[a:b],prices,valid,active,end,row.paid,row.side,.5*row.risk,False)
    if tag=="unknown":
        for rec in pair:
            rec.update(outcome="signal_support",reason="signal_support",pnl=np.nan,min_mark=np.nan,
                       incremental_pnl=np.nan,exit_ns=cut)
        return pair
    if tag!="reclaim":
        for rec in pair:
            rec["outcome"]="no_confirmed_progress"
        return pair
    if row.old_signal=="add_progress":
        assert cut==row.old_decision
    elif row.initial_trigger_ns>=0:
        raise AssertionError("frozen signal mismatch")
    recalc=amendment(book,row.side,row.paid,goal,row.risk,active,cut,deadline,lat)
    outcome=recalc["state"]
    for rec,use_add in zip(pair,(False,True)):
        rec.update(signal="add_progress",decision_ns=cut,outcome=outcome,activation=recalc["activation"])
        if outcome in ("old_trigger","deadline"):
            continue
        can_observe=recalc["activation"]>=0
        rec.update(amended=can_observe,trigger_px=row.paid,goal_px=goal,requested_qty=int(use_add),
                   proposed_qty=int(use_add and recalc["added"]))
        with_add=use_add and recalc["added"]
        if with_add:
            rec.update(action="add",action_side=row.side,qty=1,entry_ns=recalc["activation"],
                       entry_px=recalc["entry_px"],visible_entry_qty=recalc["entry_size"],
                       planned_loss=max(0.,row.side*(recalc["entry_px"]-row.paid)))
        if not use_add and outcome=="exit_depth":
            rec["outcome"]="tighten_only"
        end_idx=recalc["exit_idx"]
        cash=recalc["combined_cash"] if use_add else recalc["first_cash"]
        rec.update(reason=recalc["new_reason"] if np.isfinite(cash) else rec["outcome"],
                   pnl=cash,exit_px=recalc["exit_px"],visible_exit_qty=recalc["exit_size"],
                   action_exit_ns=int(book.t[end_idx]) if end_idx>=0 else -1,
                   exit_ns=int(book.t[end_idx]) if end_idx>=0 else max(cut,book.t[-1]),
                   incremental_pnl=cash-row.initial_pnl,min_mark=np.nan)
        if np.isfinite(cash):
            k=book.t.searchsorted(row.fill_ns)
            marks=row.side*(mark[k:end_idx+1]-row.paid)
            if with_add:
                marks+=np.where(book.t[k:end_idx+1]>=rec["entry_ns"],
                                row.side*(mark[k:end_idx+1]-rec["entry_px"]),0.)
            rec["min_mark"]=min(0.,float(marks.min()),cash)
    return pair


def simulate():
    keys=["episode_id","latency_ms"]
    old=pd.read_parquet(OUT/"paths.parquet",filters=[("rule","in",["one_shot","add_confirmed_1"])])
    initial=old[old.rule.eq("one_shot")]
    signals=old.loc[old.rule.eq("add_confirmed_1"),keys+["decision_ns","signal"]].rename(
        columns={"decision_ns":"old_decision","signal":"old_signal"})
    support=pd.read_parquet(RANGE/"fills.parquet",columns=keys+["support_end_ns","seg"])
    source=initial.merge(signals,on=keys,validate="one_to_one").merge(support,on=keys,validate="one_to_one")
    catalog={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    rows=[]
    for date,group in source.groupby("date"):
        market,seg=native(catalog[date])
        sec=pd.read_parquet(CACHE/date/"seconds.parquet",columns=["t","bid","ask","seg"])
        seconds=tuple(sec[k].to_numpy() for k in ("t","bid","ask","seg"))
        for _,r in group.iterrows():
            rows.extend(alternatives(r,market,seg,seconds))
    paths=pd.concat([initial,pd.DataFrame(rows)],ignore_index=True)
    paths.to_parquet(OUT/"tighten_paths.parquet",index=False)
    return paths


def results(paths,suffix=""):
    frequency=pd.read_parquet(RANGE/"ledger.parquet",filters=[("rule","==","ssl"),("latency_ms","==",100)])
    scores=frequency.set_index("episode_id").ssl
    cutoff=pd.read_csv(RANGE/"accounts.csv").query("rule=='ssl' and latency_ms==100 and cohort=='all'").threshold.unique()
    assert len(cutoff)==1
    accounts,pairs,coverage=[],[],[]
    for (split,ms),g in paths.groupby(["split","latency_ms"]):
        amended=g[g.rule.eq("tight_only")].set_index("episode_id").pnl
        for scope in ("all","previous_ssl"):
            ledgers={}
            group_key=dict(split=split,latency_ms=ms,cohort=scope)
            for arm,unsorted in g.groupby("rule"):
                frame=unsorted.sort_values(["date","visit_ns","episode_id"]).reset_index(drop=True)
                if arm=="tight_add":
                    # Attribute only the marginal contract to the add.
                    frame["incremental_pnl"]=frame.pnl-frame.episode_id.map(amended)
                gate=frame.eligible & ((scope=="all") | (frame.episode_id.map(scores)>=cutoff[0]))
                stats,ledger=account(frame,gate.to_numpy())
                if suffix:
                    # The raw supplement recovers the combined closing price only.
                    stats.pop("equity_mark_min")
                    stats.pop("marked_loss_gt_budget")
                accounts.append(dict(**group_key,rule=arm,**stats))
                ledgers[arm]=ledger
                if arm!="tight_add":
                    continue
                admitted=gate&frame.signal.eq("add_progress")
                for state,cases in frame[admitted].groupby("outcome"):
                    coverage.append(dict(**group_key,state=state,count=len(cases),raw_adds=cases.qty.sum(),
                                         known=cases.pnl.notna().sum(),submitted=ledger.loc[cases.index,"status"].isin([1,3]).sum()))
            for arm,base in (("tight_add","tight_only"),("tight_only","one_shot"),("tight_add","one_shot")):
                pairs.append(dict(**group_key,arm=arm,control=base,**differences(ledgers[arm],ledgers[base])))
    pd.DataFrame(accounts).to_csv(OUT/f"tighten_accounts{suffix}.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/f"tighten_pairs{suffix}.csv",index=False)
    pd.DataFrame(coverage).to_csv(OUT/f"tighten_coverage{suffix}.csv",index=False)


def fetch_depth(job):
    member,groups,by_date=job
    records=[]
    captures=[]
    catalog={s["date"]:s for s in groups}
    for s in groups:
        capture=json.loads((ROOT/"market"/s["key"]/"manifest.json").read_text())["input"]
        captures.append(dict(key=s["date"],**{k:capture[k] for k in ("first_ordinal","last_ordinal","route","records")}))
    for date,tape in capture_tapes(member["archive"],member["member"],captures,block_records=262144):
        s=catalog[date]
        quotes=pq.read_table(ROOT/"market"/s["key"]/"quotes.parquet",
                     columns=["available_ns","valid","bid_nano","ask_nano","bid_size","ask_size"])
        t=quotes["available_ns"].to_numpy()
        ends=np.flatnonzero(tape["flags"]&128)
        np.testing.assert_array_equal(t,tape["ts"][ends])
        dates=np.unique(by_date[date])
        ids=t.searchsorted(dates,"right")-1
        assert np.array_equal(t[ids],dates) and quotes["valid"].to_numpy()[ids].all()
        cols=[quotes[k].to_numpy()[ids] for k in ("bid_nano","ask_nano","bid_size","ask_size")]
        buy,sell=reconstruct(tape["action"],tape["side"],tape["price"],tape["size"],tape["order_id"],
                             ends[ids],*cols)
        assert (buy!=-2).all() and (sell!=-2).all()
        for stamp,bid,ask in zip(dates,buy,sell):
            records.append(dict(date=date,exit_ns=int(stamp),bid2=bid/NS if bid>0 else np.nan,
                                ask2=ask/NS if ask>0 else np.nan))
    return records


def depth_cash(paths,depth):
    out=paths.merge(depth,on=["date","exit_ns"],how="left",validate="many_to_one")
    mask=out.rule.eq("tight_add")&out.reason.eq("exit_depth")
    px=out.bid2.where(out.side==1,out.ask2)
    ok=px.notna()&mask
    assert (out.loc[ok,"side"]*(px[ok]-out.loc[ok,"exit_px"])<=EPS).all()
    out.loc[ok,"pnl"]=out.loc[ok,"side"]*(2*px[ok]-out.loc[ok,"paid"]-out.loc[ok,"entry_px"])
    out.loc[ok,"incremental_pnl"]=out.loc[ok,"pnl"]-out.loc[ok,"initial_pnl"]
    out.loc[ok,"outcome"]="add_depth_resolved"
    out.loc[ok,"reason"]="tightened_exit_depth_resolved"
    out.loc[ok,"exit_px"]=px[ok]
    return out


def supplement(paths,workers):
    missing=paths[paths.rule.eq("tight_add") & paths.reason.eq("exit_depth")].copy()
    if missing.empty:
        return paths
    sources=json.loads((CACHE.parent/"sources.json").read_text())
    members={m["key"]:m for m in json.loads((ROOT/"run_config.json").read_text())["members"]}
    by_date={date:g.exit_ns.to_numpy(dtype=np.int64) for date,g in missing.groupby("date")}
    batches={}
    for s in sources:
        if s["date"] in by_date:
            batches.setdefault(s["key"].split("/")[0],[]).append(s)
    jobs=[(members[key],sources,{s["date"]:by_date[s["date"]] for s in sources}) for key,sources in batches.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[r for day in pool.map(fetch_depth,jobs) for r in day]
    depth=pd.DataFrame(rows)
    out=depth_cash(paths,depth)
    keys=["episode_id","latency_ms"]
    audit=missing[keys].merge(out[out.rule.eq("tight_add")],on=keys,validate="one_to_one")
    audit[["episode_id","latency_ms","date","side","exit_ns","bid2","ask2","pnl"]].to_parquet(
        OUT/"tighten_depth_receipts.parquet",index=False)
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--depth",action="store_true")
    cli.add_argument("--score-depth",action="store_true")
    cli.add_argument("--workers",type=int,default=3)
    args=cli.parse_args()
    if args.score_depth:
        cached=pd.read_parquet(OUT/"tighten_depth_receipts.parquet",columns=["date","exit_ns","bid2","ask2"])
        results(depth_cash(pd.read_parquet(OUT/"tighten_paths.parquet"),cached.drop_duplicates()),"_depth")
    elif args.depth:
        results(supplement(pd.read_parquet(OUT/"tighten_paths.parquet"),args.workers),"_depth")
    else:
        results(simulate())
