"""Precommitted top-price IOC caps for one-unit adds to a live initial position."""
import argparse
import json

import numpy as np
import pandas as pd

from experiments.poi_route_risk.prepare import CACHE, NS, quotes
from experiments.poi_range_ssl.execution import GAME
from .evaluate import OUT, PREVIOUS, account, differences


def price_limit(side, first, risk, goal, required):
    stop = first-side*risk
    geometry = (goal+required*stop)/(1+required)
    original_cap = first+side*risk
    raw = min(geometry,original_cap) if side==1 else max(geometry,original_cap)
    ticks = np.floor(raw*10+1e-8) if side==1 else np.ceil(raw*10-1e-8)
    return ticks/10.


def passes_price_limit(side, price, limit):
    return side*(price-limit)<=1e-8


def arrivals(old):
    origins=pd.read_parquet(PREVIOUS/"fills.parquet",columns=["episode_id","latency_ms","support_end_ns","seg"])
    old=old.merge(origins,on=["episode_id","latency_ms"],validate="one_to_one",sort=False)
    sources={r["date"]:r for r in json.loads((CACHE.parent/"sources.json").read_text())}
    selected=old[old.signal.eq("add_progress")]
    receipts=[]
    for date,g in selected.groupby("date"):
        t,bid,ask,seg,_=quotes(sources[date])
        for r in g.itertuples():
            latency=r.latency_ms*1_000_000
            j=t.searchsorted(r.decision_ns+latency)
            deadline=r.visit_ns+GAME
            supported=(j<len(t) and t[j]<=r.support_end_ns and seg[j]==r.seg and
                       t[j]-r.decision_ns<=NS and r.decision_ns+2*latency<deadline and t[j]+latency<deadline)
            price=(ask[j] if r.side==1 else bid[j])/NS if supported else np.nan
            if r.entry_ns>=0:
                assert supported and t[j]==r.entry_ns and abs(price-r.entry_px)<1e-8
            if r.reason=="add_support":
                assert not supported
            if supported:
                old_cap=r.paid+r.side*r.risk
                allowed=passes_price_limit(r.side,price,old_cap)
                assert allowed==(r.reason!="add_price_cap")
            receipts.append(dict(episode_id=r.episode_id,latency_ms=r.latency_ms,
                                 arrival_ns=int(t[j]) if supported else -1,arrival_px=price))
    result=pd.DataFrame(receipts)
    result["arrival_ns"]=result.arrival_ns.astype("Int64")
    return result


def tighten(old,first,required):
    new=old.copy()
    new["rule"]=f"add_room_{required:g}"
    new["limit_px"]=[price_limit(s,e,r,g,required) if np.isfinite(g) else np.nan
        for s,e,r,g in zip(new.side,new.paid,new.risk,new.goal_px)]
    public=new.signal.eq("add_progress") & new.arrival_px.notna()
    away=new.side*(new.arrival_px-new.limit_px)>1e-8
    # A missing arrival remains unknown. An observed price outside the IOC limit
    # rejects before the added position could require any uncertain exit depth.
    veto=public & away & new.reason.ne("add_price_cap")
    new["room_veto"]=veto
    new["old_reason"]=old.reason
    for field in ("pnl","min_mark","incremental_pnl","entry_ns","entry_px","action_exit_ns","exit_px",
                  "qty","action_side","planned_loss","visible_entry_qty","visible_exit_qty","action"):
        new.loc[veto,field]=first.loc[veto,field]
    new.loc[veto,"reason"]="room_cap"
    new.loc[veto,"exit_ns"]=np.maximum(new.loc[veto,"initial_end_ns"],new.loc[veto,"arrival_ns"])
    keep=public & ~away
    reward=new.side*(new.goal_px-new.arrival_px)
    risk=new.side*(new.arrival_px-new.trigger_px)
    assert (reward[keep]+1e-8>=required*risk[keep]).all()
    return new


def make_paths():
    path=pd.read_parquet(OUT/"paths.parquet",filters=[("rule","in",["one_shot","add_confirmed_1"])])
    keys=["episode_id","latency_ms"]
    src=path[path.rule.eq("add_confirmed_1")].sort_values(keys).reset_index(drop=True)
    old=src.merge(arrivals(src),on=keys,how="left",validate="one_to_one",sort=False)
    old["arrival_ns"]=old.arrival_ns.fillna(-1).astype("int64")
    first=path[path.rule.eq("one_shot")].sort_values(keys).reset_index(drop=True)
    assert old[keys].equals(first[keys])
    old["old_reason"]=old.reason
    old["room_veto"]=False
    first["old_reason"]=first.reason
    first["room_veto"]=False
    arms=[first,old]+[tighten(old,first,rr) for rr in (1.,1.5)]
    out=pd.concat(arms,ignore_index=True)
    out.to_parquet(OUT/"add_geometry_paths.parquet",index=False)
    return out


def depth_overlay(paths):
    depth=pd.read_parquet(OUT/"depth_paths.parquet",filters=[("rule","==","add_confirmed_1")])
    dates=depth.date.unique()
    patch=depth[depth.pnl_l1.isna() & depth.pnl.notna()].copy()
    patch["exit_ns"]=patch.exit_ns.astype("Int64")
    fields=["episode_id","latency_ms","pnl","exit_ns","exit_px","qty","reason"]
    out=paths[paths.date.isin(dates)].merge(patch[fields],on=fields[:2],suffixes=("","_l2"),how="left",validate="many_to_one")
    restore=out.rule.ne("one_shot") & ~out.room_veto & out.pnl.isna() & out.pnl_l2.notna()
    for field in fields[2:]:
        out.loc[restore,field]=out.loc[restore,field+"_l2"].astype(out[field].dtype)
    out.loc[restore,"incremental_pnl"]=out.loc[restore,"pnl"]-out.loc[restore,"initial_pnl"]
    return out


def describe(data,suffix):
    old=pd.read_parquet(PREVIOUS/"ledger.parquet",filters=[("rule","==","ssl"),("latency_ms","==",100)])
    scores=old.set_index("episode_id").ssl
    thresholds=pd.read_csv(PREVIOUS/"accounts.csv").query("rule=='ssl' and cohort=='all' and latency_ms==100").threshold
    assert thresholds.nunique()==1
    summary,comparisons,coverage=[],[],[]
    for (split,ms),all_rows in data.groupby(["split","latency_ms"]):
        for label in ("all","previous_ssl"):
            books={}
            key=dict(split=split,latency_ms=ms,cohort=label)
            for name,rows in all_rows.groupby("rule"):
                frame=rows.sort_values(["date","visit_ns","episode_id"]).reset_index(drop=True)
                gate=frame.eligible.copy()
                if label=="previous_ssl":
                    gate &= frame.episode_id.map(scores)>=thresholds.iloc[0]
                stats,b=account(frame,gate.to_numpy())
                # Depth supplement resolves exit prices, without a full two-lot intratrade equity path.
                if suffix:
                    stats.pop("equity_mark_min")
                    stats.pop("marked_loss_gt_budget")
                summary.append(dict(**key,rule=name,**stats))
                books[name]=b
                signal=frame[gate & frame.signal.eq("add_progress")]
                known=signal[signal.arrival_px.notna()]
                filled=known[known.qty.gt(0)]
                geom=filled.side*(filled.goal_px-filled.entry_px)
                risk=filled.side*(filled.entry_px-filled.trigger_px)
                coverage.append(dict(**key,rule=name,eligible=gate.sum(),onsets=len(frame),signals=len(signal),
                    arrival_observed=len(known),baseline_cap=known.old_reason.eq("add_price_cap").sum(),
                    room_veto=known.room_veto.sum(),exit_depth_excluded=(known.room_veto & known.old_reason.eq("exit_depth")).sum(),
                    raw_fills=len(filled),unknown_cash=signal.pnl.isna().sum(),nonpositive_stop_risk=(risk<=0).sum(),
                    mean_extra_known=filled.incremental_pnl.mean(),median_reward_risk=(geom/risk.where(risk>0)).median()))
            for name in ("add_room_1","add_room_1.5","add_confirmed_1"):
                for ctrl in ("one_shot","add_confirmed_1"):
                    if name!=ctrl:
                        comparisons.append(dict(**key,rule=name,control=ctrl,**differences(books[name],books[ctrl])))
    pd.DataFrame(summary).to_csv(OUT/f"add_geometry_accounts{suffix}.csv",index=False)
    pd.DataFrame(comparisons).to_csv(OUT/f"add_geometry_pairs{suffix}.csv",index=False)
    pd.DataFrame(coverage).to_csv(OUT/f"add_geometry_coverage{suffix}.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth",action="store_true",help="apply cached reconstructed depth on its independent dates")
    if parser.parse_args().depth:
        describe(depth_overlay(pd.read_parquet(OUT/"add_geometry_paths.parquet")),"_depth")
    else:
        describe(make_paths(),"")
