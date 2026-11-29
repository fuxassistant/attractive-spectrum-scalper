"""Paired daily improvement, complete-calendar median bounds and friction attribution."""
import argparse

import numpy as np
import pandas as pd

from .market import DEST,WEEKS


def med_bounds(settled,total):
    a=np.asarray(settled,dtype=float)
    a=a[np.isfinite(a)]
    missing=total-len(a)
    return (float(np.median(np.r_[a,np.full(missing,-np.inf)])),
            float(np.median(np.r_[a,np.full(missing,np.inf)])))


def components(actions,market):
    joined=actions.merge(market,on=["day","week","available_ms"],validate="many_to_one").sort_values(
        ["anchor","rt","rule","day","available_ms"])
    keys=["anchor","rt","rule","day","week"]
    prior=joined.groupby(keys).spot_position.shift(fill_value=0)
    joined["delta"]=joined.spot_position-prior
    joined["vol"]=joined.delta.abs()
    working=joined[joined.vol.gt(0)].copy()
    small=working.vol.eq(1)
    buy=working.delta.gt(0)
    mid=(working.fill_bid+working.fill_ask)/2
    top=np.where(buy,working.fill_ask,working.fill_bid)
    price=np.where(small,np.where(buy,working.fill_one_ask,working.fill_one_bid),np.where(buy,working.two_ask,working.two_bid))
    assert np.isfinite(price).all() and np.all(working.decision_segment==working.fill_segment)
    working["mid_gross"]=-working.delta*mid
    working["top_crossing"]=working.delta*(top-mid)
    working["depth_cost"]=working.delta*(price-top)
    working["commission"]=working.vol*working.rt/2
    working["posending"]=working.spot_position
    c=working.groupby(keys).agg(mid_gross=("mid_gross","sum"),top_crossing=("top_crossing","sum"),
        depth_cost=("depth_cost","sum"),commission=("commission","sum"),changes=("delta","size"))
    all_days=joined.groupby(keys).agg(flat_clocks=("spot_position",lambda x:x.eq(0).sum()),decisions=("spot_position","count"))
    return all_days.join(c,how="left").fillna(0).reset_index()


def summarize_daily(subset,rule,fee,anchor,scope):
    a=subset[subset.rule.eq(rule)].set_index("day").sort_index()
    base=subset[subset.rule.eq("unmodified")].set_index("day").sort_index()
    pair=a.spot.notna()&base.spot.notna()
    p=a[pair];before=base[pair]
    delta=p.spot-before.spot
    rows=pd.DataFrame(dict(day=p.index,week=p.week,anchor=anchor,rt=fee,rule=rule,scope=scope,
        base_net=before.spot,net=p.spot,delta=delta,base_turnover=before.turnover,turnover=p.turnover)).reset_index(drop=True)
    per_week=p.groupby("week").spot.sum()
    week_delta=delta.groupby(p.week).sum()
    known=p.groupby("week").spot.agg(["size","sum"])
    complete=known.loc[known["size"].eq(5),"sum"]
    lo,hi=med_bounds(complete,4)
    proper_delta=week_delta.reindex(complete.index)
    dlo,dhi=med_bounds(proper_delta,4)
    info=dict(anchor=anchor,rt=fee,rule=rule,scope=scope,shared_days=len(p),net=p.spot.sum(),delta=delta.sum(),
        wins_vs_base=delta.gt(1e-7).sum(),ties_vs_base=delta.abs().le(1e-7).sum(),loss_vs_base=delta.lt(-1e-7).sum(),
        green_days=p.spot.gt(1e-7).sum(),zero_days=p.spot.abs().le(1e-7).sum(),loss_days=p.spot.lt(-1e-7).sum(),
        med_daily_delta=delta.median(),med_daily_net=p.spot.median(),
        best_day=p.spot.idxmax(),best_day_value=p.spot.max(),net_without_best_day=p.spot.sum()-p.spot.max(),
        best_subtotal_week=per_week.idxmax(),best_subtotal_week_value=per_week.max(),
        net_without_best_week_subtotal=p.spot.sum()-per_week.max(),
        best_gain_day=delta.idxmax(),delta_without_best_gain_day=delta.sum()-delta.max(),
        delta_without_best_gain_week=delta.sum()-week_delta.max(),full_weeks=len(complete),
        median_known_full_weeks=complete.median(),calendar_median_low=lo,calendar_median_high=hi,
        paired_calendar_median_low=dlo,paired_calendar_median_high=dhi,
        turnover=p.turnover.sum(),entries=p.entries.sum(),flat_share=p.flat_clocks.sum()/p.decisions.sum(),
        mid_gross=p.mid_gross.sum(),top_crossing=p.top_crossing.sum(),depth_cost=p.depth_cost.sum(),commission=p.commission.sum(),
        gross_delta=(p.mid_gross-before.mid_gross).sum(),saved_spread=(before.top_crossing-p.top_crossing).sum(),
        saved_depth=(before.depth_cost-p.depth_cost).sum(),saved_fees=(before.commission-p.commission).sum())
    np.testing.assert_allclose(info["gross_delta"]+info["saved_spread"]+info["saved_depth"]+info["saved_fees"],info["delta"],rtol=0,atol=1e-6)
    return info,rows


def run(cost,seed=31,tag=None):
    directory=DEST/"hysteresis"/(tag or f"seed{seed}_oneway{cost:g}")
    ledger=pd.read_csv(directory/"actor_daily.csv")
    path=pd.read_parquet(directory/"actor_commands.parquet")
    columns=["day","week","available_ms","fill_bid","fill_ask","fill_one_bid","fill_one_ask","two_bid","two_ask","decision_segment","fill_segment"]
    c=components(path,pd.read_parquet(DEST/"schedule.parquet",columns=columns))
    dates=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
    initial=set(dates.loc[dates["spot_rt_0"].notna(),"day"])
    f=ledger.merge(c,on=["anchor","rt","rule","day","week"],validate="one_to_one")
    mask=f.spot.notna()
    estimated=f.mid_gross-f.top_crossing-f.depth_cost-f.commission
    np.testing.assert_allclose(f.loc[mask,"spot"],estimated[mask],rtol=0,atol=1e-6)
    f.to_csv(directory/"cash_components.csv",index=False)
    bounds=[]
    for (anchor,fee,rule),g in f.groupby(["anchor","rt","rule"]):
        for scope,rows in (("all_20",g),("same_16",g[g.day.isin(initial)])):
            chunks=rows.groupby("week").spot.agg(["size","count","sum"])
            complete=chunks["sum"][chunks["size"].eq(5)&chunks["count"].eq(5)]
            low,high=med_bounds(complete,4)
            bounds.append(dict(anchor=anchor,rt=fee,rule=rule,scope=scope,known_dates=rows.spot.count(),
                known_week_count=len(complete),known_week_median=complete.median(),calendar_median_low=low,
                calendar_median_high=high,missing_dates=" ".join(rows.loc[rows.spot.isna(),"day"])))
    pd.DataFrame(bounds).to_csv(directory/"calendar_bounds.csv",index=False)
    rates=[];records=[]
    for (anchor,fee),g in f.groupby(["anchor","rt"]):
        for scope,p in (("all_observed_dates",g),("same_16",g[g.day.isin(initial)])):
            for rule in sorted(g.rule.unique()):
                info,rows=summarize_daily(p,rule,fee,anchor,scope)
                rates.append(info);records.append(rows)
    pd.concat(records,ignore_index=True).to_csv(directory/"paired_deltas.csv",index=False)
    pd.DataFrame(rates).to_csv(directory/"paired_audit.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cost",type=float)
    parser.add_argument("--seed",type=int,default=31)
    parser.add_argument("--tag")
    options=parser.parse_args()
    run(options.cost,options.seed,options.tag)
