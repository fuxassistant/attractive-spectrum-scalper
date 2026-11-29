"""Audit preserved target-position streams on native books, including self-contained closed episodes."""
import json

import numpy as np
import pandas as pd

from .market import DEST,WEEKS,POLICIES,commands
from ..spot_native import DEST as NATIVE,first_cross_by_epoch


def order_price(r,delta):
    ok=(pd.notna(r.decision_segment) and r.decision_segment==r.fill_segment)
    use="ask" if delta>0 else "bid"
    size=abs(delta)
    spot=getattr(r,("fill_one_" if size==1 else "two_")+use) if ok else np.nan
    gc_ok=(bool(r.gc_route_known) and pd.notna(r.gc_dec_seg) and r.gc_dec_seg>=0 and r.gc_dec_seg==r.gc_fill_seg)
    gc=getattr(r,"gc_fill_"+use) if gc_ok else np.nan
    capacity=getattr(r,"gc_fill_asize" if delta>0 else "gc_fill_bsize") if gc_ok else 0.
    mid=(r.fill_bid+r.fill_ask)/2. if ok else np.nan
    return spot,gc,capacity>=size,mid


def cash_groups(orders,keys):
    totals=orders.groupby(keys,sort=False).agg(
        changes=("delta","size"),turnover=("quantity","sum"),entries=("nonflat","sum"),reversals=("flip","sum"),
        source=("source_cash","sum"),spot=("spot_cash","sum"),spot_known=("spot_cash","count"),
        gc_top=("gc_cash","sum"),gc_known=("gc_cash","count"),gc_capacity_missing=("gc_thin","sum"),
        extra_depth_cost=("depth_slippage","sum"),halfspread=("halfspread","sum"),
        spot_fresh=("spot_fresh","all"),quarantine_valid=("quarantine_ok","all"))
    for k,c in (("spot","spot_known"),("gc_top","gc_known")):
        totals[k]=totals[k].where(totals[c].eq(totals.changes))
    totals["gc_strict"]=totals.gc_top.where(totals.gc_capacity_missing.eq(0))
    for fee in (0,.25,.50):
        name="spot_rt_"+str(fee)
        totals[name]=totals.spot-totals.turnover*fee/2
    return totals.reset_index()


def fixed(model,market):
    source=commands(model)
    frame=source.merge(market,on=["day","week","available_ms"],how="left",validate="one_to_one")
    orders=[];episode_gaps=[];dayrows=[]
    for day,g in frame.groupby("day",sort=True):
        prior=int(g.previous_position.iat[0]);last_seg=-1;last_gc=-1;episode=-1;gap=gc_gap=False;anchor=prior
        for r in g.itertuples():
            desired=int(r.intended_position)
            if prior!=0:
                gap=gap or pd.isna(r.decision_segment) or r.decision_segment!=last_seg
                gc_gap=gc_gap or pd.isna(r.gc_dec_seg) or r.gc_dec_seg<0 or r.gc_dec_seg!=last_gc
            delta=desired-prior
            if delta:
                if prior==0:episode+=1;gap=gc_gap=False
                price,gc,enough,mid=order_price(r,delta);size=abs(delta)
                top=r.fill_ask if delta>0 else r.fill_bid
                fill_stamp=int(r.fill_source_ns) if pd.notna(r.fill_source_ns) else -1
                clean_fill=np.isfinite(price) and (pd.isna(r.cross_start_ns) or fill_stamp<r.cross_start_ns)
                orders.append(dict(model=model,week=r.week,day=r.day,episode=episode,available_ms=r.available_ms,delta=delta,
                    quantity=size,nonflat=int(desired!=0),flip=int(size==2),source_px=r.fill_price,spot_px=price,
                    gc_px=gc,source_cash=-delta*r.fill_price-size*.1,spot_cash=-delta*price,gc_cash=-delta*gc,
                    gc_thin=bool(np.isfinite(gc) and not enough),quarantine_ok=clean_fill,
                    spot_fresh=bool(np.isfinite(price) and r.decision_age_ms<=1000 and r.fill_age_ms<=1000),
                    depth_slippage=delta*(price-top) if np.isfinite(price) else np.nan,
                    halfspread=delta*(top-mid) if np.isfinite(price) else np.nan))
                if desired==0:
                    episode_gaps.append(dict(model=model,day=day,episode=episode,spot_held_gap=gap,gc_held_gap=gc_gap))
            prior=desired
            last_seg=r.decision_segment
            last_gc=r.gc_dec_seg
        dayrows.append(dict(model=model,day=day,week=g.week.iat[0],n=len(g),source_parent=g.net_delta.sum(),
                            different_effective=(g.intended_position!=g.position).sum(),starting=anchor,ending=prior))
    daily=pd.DataFrame(dayrows)
    if not orders:
        return pd.DataFrame(),pd.DataFrame(),daily
    order=pd.DataFrame(orders)
    episode=cash_groups(order,["model","week","day","episode"]).merge(pd.DataFrame(episode_gaps),
        on=["model","day","episode"],how="left",validate="one_to_one")
    daily=daily.merge(cash_groups(order,["model","week","day"]),on=["model","week","day"],how="left",validate="one_to_one")
    gaps=episode.groupby("day").agg(spot_held_gap=("spot_held_gap","any"),gc_held_gap=("gc_held_gap","any"))
    daily=daily.merge(gaps,on="day",how="left",validate="one_to_one")
    return order,episode,daily


def schedule():
    f=pd.read_parquet(DEST/"schedule.parquet")
    parts=[]
    for week,g in f.groupby("week"):
        depth=pd.read_parquet(DEST/(week+"_depth.parquet"))[["source_ns","epoch"]]
        p=g.merge(depth,left_on="fill_source_ns",right_on="source_ns",how="left",validate="many_to_one",suffixes=("","_exact"))
        limit=first_cross_by_epoch(NATIVE/week)
        p["cross_start_ns"]=pd.array([limit.get(v) for v in p.epoch],dtype="Int64")
        parts.append(p)
    return pd.concat(parts,ignore_index=True)


def stats(d):
    rows=[]
    for model,g in d.groupby("model"):
        for venue in ("source_parent","spot_rt_0","spot_rt_0.25","spot_rt_0.5","gc_top","gc_strict","spot_continuous","spot_fresh_only","spot_epoch_quarantine"):
            seen=g[venue].notna()
            w=g.groupby("week")[venue].agg(["size","count","sum"])
            valid=w["size"]==w["count"]
            rows.append(dict(model=model,market=venue,available_days=len(g),known_days=seen.sum(),fully_known_weeks=valid.sum(),
                             known_day_cash=g.loc[seen,venue].sum(),full=g[venue].sum(min_count=len(g)),week_median=w.loc[valid,"sum"].median(),
                             positive_dates=g[venue].gt(0).sum(),positive_weeks=w.loc[valid,"sum"].gt(0).sum(),
                             worst_day=g.loc[seen,venue].min(),best_day=g.loc[seen,venue].max()))
    return pd.DataFrame(rows)


def run():
    market=schedule()
    daily=[];sets=[];fills=[]
    for policy in POLICIES:
        o,e,d=fixed(policy,market)
        if len(o):fills.append(o);sets.append(e)
        daily.append(d)
    d=pd.concat(daily,ignore_index=True)
    flat=d.changes.isna()&d.starting.eq(0)&d.ending.eq(0)
    cash=["changes","turnover","entries","reversals","source","spot","spot_known","gc_top","gc_known","gc_capacity_missing",
          "extra_depth_cost","halfspread","gc_strict","spot_rt_0","spot_rt_0.25","spot_rt_0.5"]
    d.loc[flat,cash]=0.
    d.loc[flat,["spot_held_gap","gc_held_gap"]]=False
    d.loc[flat,["spot_fresh","quarantine_valid"]]=True
    boundary=d.starting.eq(0)&d.ending.eq(0)
    d["scope_flat"]=boundary
    check=d[boundary & d.different_effective.eq(0)]
    np.testing.assert_allclose(check.source,check.source_parent,atol=1e-7,rtol=0)
    for col in ("spot","gc_top","gc_strict","spot_rt_0","spot_rt_0.25","spot_rt_0.5"):
        d.loc[~boundary,col]=np.nan
    d["spot_continuous"]=d.spot.where(d.spot_held_gap.eq(False))
    d["spot_fresh_only"]=d.spot.where(d.spot_fresh.eq(True))
    d["spot_epoch_quarantine"]=d.spot.where(d.quarantine_valid.eq(True))
    d.to_csv(DEST/"fixed_daily.csv",index=False)
    stats(d).to_csv(DEST/"fixed_scores.csv",index=False)
    e=pd.concat(sets,ignore_index=True)
    e.to_parquet(DEST/"fixed_episodes.parquet",index=False,compression="zstd")
    pd.concat(fills,ignore_index=True).to_parquet(DEST/"fixed_orders.parquet",index=False,compression="zstd")
    pairs=[]
    for (m,w),g in e.groupby(["model","week"]):
        g=g[g.episode.ge(0) & g.spot_held_gap.notna()]
        for gm in ("gc_top","gc_strict"):
            p=g.dropna(subset=["spot",gm])
            pairs.append(dict(model=m,week=w,gc_market=gm,episodes=len(g),joint_known=len(p),joint_turnover=p.turnover.sum(),
                              source=p.source.sum(),gc=p[gm].sum(),spot0=p.spot.sum(),spot025=p["spot_rt_0.25"].sum(),
                              spot050=p["spot_rt_0.5"].sum(),halfspread=p.halfspread.sum(),depth_slippage=p.extra_depth_cost.sum()))
    pd.DataFrame(pairs).to_csv(DEST/"fixed_paired_episodes.csv",index=False)


if __name__=="__main__":run()
