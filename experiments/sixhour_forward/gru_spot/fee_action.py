"""Reprice each candidate position change from its contemporaneous native 1/2-oz VWAP."""
import argparse
import json

import numpy as np
import pandas as pd

from experiments.sixhour_lab.legacy import SCRATCH
from .actor import run_native
from .contexts import BOOK_FIELDS,weekly_context
from .fee_context import OUT,money
from .threshold_audit import med_bounds


MODES=("neutral","constant_by_size","walk1_all_sizes","walk_by_size")


def costs():
    frames=pd.concat([pd.read_parquet(p) for p in sorted((OUT/"depth_at_decision").glob("*.parquet"))],ignore_index=True)
    assert frames.week.nunique()==4 and frames.available_ms.is_unique
    assert (frames.decision_source_ns<=frames.available_ms*1_000_000).all()
    mid=(frames.bid+frames.ask)/2
    fields=["sell_one","buy_one","sell_two","buy_two"]
    frames["sell_one"]=.125+mid-frames.one_bid
    frames["buy_one"]=.125+frames.one_ask-mid
    frames["sell_two"]=.125+mid-frames.two_bid
    frames["buy_two"]=.125+frames.two_ask-mid
    assert np.isfinite(frames[fields]).all().all()
    assert (frames.sell_two>=frames.sell_one-1e-8).all() and (frames.buy_two>=frames.buy_one-1e-8).all()
    first=frames.day.min()
    previous=frames.loc[frames.day.eq(first),fields].mean().to_numpy()
    d=json.loads((OUT/"cost_receipt.json").read_text())
    assert first<min(d["primary_days"])
    future=pd.read_parquet(OUT.parent/"schedule.parquet",columns=["available_ms","decision_segment","fill_segment","fill_bid","fill_ask",
        "fill_one_bid","fill_one_ask","two_bid","two_ask"])
    aligned=frames.merge(future,on="available_ms",suffixes=("_decision","_fill"),validate="one_to_one")
    aligned=aligned[aligned.decision_segment.eq(aligned.fill_segment)]
    stats=[]
    for scope,s in (("all20",aligned),("common16",aligned[aligned.day.isin(d["primary_days"])])):
        mid_fill=(s.fill_bid+s.fill_ask)/2
        for suffix,sign,tag in (("ask",1,"buy"),("bid",-1,"sell")):
            top=s[tag+"_one"]
            exact=s[tag+"_two"]
            real=.125+sign*(s["two_"+suffix+"_fill"]-mid_fill)
            p=real.notna()
            stats.append(dict(scope=scope,direction=tag,known=p.sum(),walk1_T=top[p].mean(),walk2_T=exact[p].mean(),
                walk2_fill=real[p].mean(),walk1_error=(top[p]-real[p]).abs().mean(),
                walk2_error=(exact[p]-real[p]).abs().mean(),walk2_correlation=exact[p].corr(real[p]),
                two_costlier=(exact[p]-top[p]).gt(1e-8).mean()))
    receipt=OUT/"decision_depth_forecast.csv"
    if not receipt.exists():pd.DataFrame(stats).to_csv(receipt,index=False)
    return frames.set_index("available_ms"),fields,previous,first


def run(seed,depth_premium=False):
    source=f"feecontext_seed{seed}_oneway0.225"
    dest=OUT/source/"action_repricing"
    if depth_premium:
        dest=dest/"posthoc_depth_premium"
    dest.mkdir(exist_ok=True,parents=True)
    quotes,fields,prior,first=costs()
    (dest/"costs.json").write_text(json.dumps(dict(reference=.225,broker=.125,actual_fill_ms=100,
        fields=fields,first_day=first,calibrated_costs=prior.tolist(),quote_clocks=len(quotes)),
        indent=2))
    records=[];logs=[];states={}
    for data,cfg,week,g,ids,emb,head in weekly_context(.225,seed,source_dir=SCRATCH/source,cache_dir=SCRATCH/"feecontext/cache"):
        assert (data.X[ids,-1]==0.).all()
        for day,h in g.groupby("day"):
            sel=h.index.to_numpy();ix=ids[sel]
            book=h[BOOK_FIELDS].to_numpy(float)
            quote=quotes.reindex(h.available_ms)[fields].to_numpy(float)
            np.testing.assert_array_equal(np.isfinite(quote[:,0]),np.isfinite(book[:,2]))
            grids={"neutral":np.full_like(quote,.225),
                   "constant_by_size":np.tile(prior if day>first else np.full(4,.225),(len(h),1)),
                   "walk1_all_sizes":quote[:,[0,1,0,1]],"walk_by_size":quote}
            if depth_premium:
                premium=np.full_like(quote,.225)
                premium[:,2:]+=quote[:,2:]-quote[:,:2]
                grids["extra_depth_only"]=premium
            spell="first" if day<"2026-08-31" else "second"
            for condition,assumed in grids.items():
                for anchor in ("daily_10000","spell_10000"):
                    for rule,k in (("unmodified",-1.),("fixed_0225",.225)):
                        key=(spell,condition,rule)
                        start=10000. if anchor=="daily_10000" else states.get(key,10000.)
                        net=np.nan;units=opens=0;act=np.full(len(h),9,np.int8)
                        if np.isfinite(start):
                            net,units,opens,_,_,_,act=run_native(emb[sel],book,data.eligible[ix],data.phase[ix],data.fill_contiguous[ix],
                                *head,start,cfg.initial_equity,cfg.minimum_equity,cfg.max_leverage,.25,k,None,0.,0.,assumed,.225)
                        if anchor=="spell_10000":states[key]=start+net
                        account=money(act,h,.25,np.zeros(len(h)))
                        if np.isfinite(net):
                            assert abs(net-(account["gross"]-account["spread_cost"]-account["depth_cost"]-account["commission"]))<1e-6
                        prev=np.r_[0,act[:-1]]
                        change=act-prev
                        trade=(act!=9)&(prev!=9)&(change!=0)
                        dx=change[trade]
                        j=(dx>0).astype(int)+2*(abs(dx)==2).astype(int)
                        at_choice=float(np.sum(abs(dx)*assumed[trade,j]))
                        real_quote=float(np.sum(abs(dx)*quote[trade,j]))
                        logs.append(pd.DataFrame(dict(day=day,week=week,available_ms=h.available_ms,condition=condition,
                            anchor=anchor,rule=rule,position=act)))
                        records.append(dict(day=day,week=week,condition=condition,anchor=anchor,rule=rule,start_equity=start,net=net,
                            units=units,entries=opens,flip_orders=(abs(dx)==2).sum(),quoted_cost=real_quote,assumed_cost=at_choice,
                            gross=account["gross"],spread_cost=account["spread_cost"],depth_cost=account["depth_cost"],
                            commission=account["commission"],mid_movement=account["mid_movement"]))
    d=pd.DataFrame(records)
    d.to_csv(dest/"daily.csv",index=False)
    a=pd.concat(logs,ignore_index=True)
    a.to_parquet(dest/"actions.parquet",compression="zstd",index=False)
    legacy=pd.read_csv(OUT/source/"daily.csv").query("variant=='code_0' and rt==0.25")
    matched=d[d.condition.eq("neutral")].merge(legacy,on=["day","anchor","rule"],suffixes=("","_old"),validate="one_to_one")
    np.testing.assert_allclose(matched.net,matched.net_old,rtol=0,atol=1e-7,equal_nan=True)
    np.testing.assert_array_equal(matched.units,matched.turnover)
    old_actions=pd.read_parquet(OUT/source/"actions.parquet",filters=[("variant","=","code_0")])
    common_actions=a[a.condition.eq("neutral")].merge(old_actions,on=["day","available_ms","anchor","rule"],validate="one_to_one",suffixes=("","_old"))
    np.testing.assert_array_equal(common_actions.position,common_actions.position_old)
    dates=set(json.loads((OUT/"cost_receipt.json").read_text())["primary_days"])
    result=[]
    for (anchor,rule),panel in d.groupby(["anchor","rule"]):
        for scope,sub in (("all20",panel),("common16",panel[panel.day.isin(dates)])):
            pivot=sub.pivot(index="day",columns="condition",values="net").dropna()
            for condition,all_g in sub.groupby("condition"):
                g=all_g[all_g.day.isin(pivot.index)]
                q=all_g.dropna(subset=["net"])
                w=q.groupby("week").net.agg(["size","sum"]);ws=w.loc[w["size"].eq(5),"sum"];lo,hi=med_bounds(ws,4)
                au=a[a.anchor.eq(anchor)&a.rule.eq(rule)&a.day.isin(pivot.index)]
                diff=au[au.condition.eq(condition)].merge(au[au.condition.eq("neutral")],on=["available_ms","day"],validate="one_to_one",suffixes=("","_base"))
                obs=diff.position.ne(9)&diff.position_base.ne(9)
                delta=pivot[condition]-pivot.neutral
                result.append(dict(scope=scope,anchor=anchor,rule=rule,condition=condition,known=len(q),net_known=q.net.sum(min_count=1),
                    weeks=len(ws),calendar_low=lo,calendar_high=hi,joint_days=len(g),net_joint=g.net.sum(min_count=1),
                    neutral_joint=pivot.neutral.sum(min_count=1),delta_neutral=delta.sum(min_count=1),
                    delta_constant=(pivot[condition]-pivot.constant_by_size).sum(min_count=1),delta_walk1=(pivot[condition]-pivot.walk1_all_sizes).sum(min_count=1),
                    better_than_neutral=delta.gt(1e-7).sum(),positive=g.net.gt(1e-7).sum(),without_best=g.net.sum(min_count=1)-g.net.max(),
                    units=g.units.sum(),entries=g.entries.sum(),flip_orders=g.flip_orders.sum(),gross=g.gross.sum(),spread_cost=g.spread_cost.sum(),
                    depth_cost=g.depth_cost.sum(),commission=g.commission.sum(),quoted_cost=g.quoted_cost.sum(),assumed_cost=g.assumed_cost.sum(),
                    mid_movement=g.mid_movement.sum(),different=(obs&diff.position.ne(diff.position_base)).sum(),compared=obs.sum()))
    pd.DataFrame(result).to_csv(dest/"scores.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("seed",type=int)
    p.add_argument("--depth-premium",action="store_true")
    args=p.parse_args();run(args.seed,args.depth_premium)
