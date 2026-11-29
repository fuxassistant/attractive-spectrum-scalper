"""Separate delayed execution of original commands from the cash-aware T-state actor."""
import argparse
import json

import numpy as np
import pandas as pd

from experiments.sixhour_lab.legacy import RESULT,SCRATCH
from .actor import run_native
from .close_wait_market import OUT
from .contexts import BOOK_FIELDS,weekly_context
from .market import DEST,POLICIES,WEEKS,commands
from .threshold_audit import med_bounds


RULES=("fixed_0","fixed_350","fixed_750","fixed_1000","fixed_3000","first_match","match_or_timeout")


def market():
    g=pd.read_parquet(OUT/"latency_grid.parquet")
    depth=pd.concat([pd.read_parquet(OUT/(w+"_depth.parquet"))[["source_ns","two_bid","two_ask"]] for w in WEEKS])
    assert depth.source_ns.is_unique
    return g.merge(depth,left_on="fill_source_ns",right_on="source_ns",validate="many_to_one",how="left")


def datasets():
    names=[(f"seed{s}_oneway{c:g}",s,c,None) for s in (31,73,151) for c in (.1,.2,.225,.25)]
    names +=[(f"{family}_seed{s}_oneway{c:g}",s,c,family) for family in ("correctday","paperstate","paperhistory","delayedfeed","paperratio")
             for s in (31,73,151) for c in ((.1,.225) if family=="correctday" else (.225,))]
    names +=[(f"cautious_seed{s}_oneway0.225",s,.225,"correctday") for s in (31,73,151)]
    return [r for r in names if (RESULT/r[0]/"metrics.csv").is_file()]


def unchanged_orders(name,data,m):
    p=data[["available_ms","day","week","position","previous_position"]].copy()
    p["delta"]=p.position-p.previous_position
    b=m.merge(p,on=["available_ms","day","week"],validate="many_to_one")
    buy=b.delta>0
    amt=b.delta.abs()
    side=np.where(amt<2,np.where(buy,b.one_ask,b.one_bid),np.where(buy,b.two_ask,b.two_bid))
    b["cash"]=np.where(amt==0,0.,-b.delta*side-amt*.125)
    b["units"]=amt
    b["entry"]=((amt>0)&b.position.ne(0)).astype(int)
    b["missing_order"]=(amt>0)&b.cash.isna()
    groups=b.groupby(["wait_rule","week","day"])
    result=groups.agg(net=("cash","sum"),turnover=("units","sum"),entries=("entry","sum"),
        missing=("missing_order","sum"),opening=("previous_position","first"),ending=("position","last")).reset_index()
    result.loc[result.missing.gt(0)|result.opening.ne(0)|result.ending.ne(0),"net"]=np.nan
    result["model"]=name
    result["anchor"]="source_fixed_commands"
    result["rule"]="unmodified"
    return result


def actor_tables(name,seed,cost,family,m):
    frames=[]
    states={}
    basedir=SCRATCH/name
    cache=SCRATCH/family/"cache" if family else None
    source_check=[]
    daily_holds=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
    known_parent=set(daily_holds.loc[daily_holds.spot_rt_0.notna(),"day"])
    action_rows=[]
    for data,cfg,week,g,ids,emb,head in weekly_context(cost,seed,source_dir=basedir,cache_dir=cache,training_encoder=True):
        from poi_strategy.replay import run_replay
        for day,h in g.groupby("day"):
            sel=h.index.to_numpy()
            ix=ids[sel]
            market_t=h[BOOK_FIELDS].to_numpy(float)
            args=[np.asarray(v[ix]) for v in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase,data.mechanical_side)]
            start=h.equity_before.iat[0]
            ref,eq,outpos=run_replay(emb[sel],*args,*head,start,0,cfg.initial_equity,1.,cost,cfg.max_leverage,cfg.minimum_equity,0)
            assert (ref[:,1]==h.position.to_numpy()).all() and abs(eq-start-h.net_delta.sum())<1e-6 and outpos==0,(name,day)
            source_check.append(dict(day=day,decisions=len(h),action_errors=0,cash_error=eq-start-h.net_delta.sum()))
            spell="first" if day<"2026-08-31" else "second"
            per_day=m[m.day.eq(day)]
            for wait in RULES:
                p=per_day[per_day.wait_rule.eq(wait)].set_index("available_ms").loc[h.available_ms]
                book=market_t.copy()
                book[:,1]=np.where(p.fill_source_ns.notna(),book[:,0],np.nan)
                book[:,4:8]=p[["one_bid","one_ask","two_bid","two_ask"]].to_numpy(float)
                if wait=="fixed_0":
                    same=np.isfinite(book[:,0])&np.isfinite(market_t[:,1])&(market_t[:,0]==market_t[:,1])
                    np.testing.assert_allclose(book[same,4:8],market_t[same,4:8],atol=1e-7,rtol=0,equal_nan=True)
                for anchor in ("daily_10000","spell_10000"):
                    for rule,k in (("unmodified",-1.),("fixed_0225",.225)):
                        key=(spell,wait,rule)
                        opening=10000. if anchor=="daily_10000" else states.get(key,10000.)
                        net=np.nan;units=opens=0
                        acts=np.full(len(h),9,np.int8)
                        if np.isfinite(opening):
                            net,units,opens,_,_,_,acts=run_native(emb[sel],book,data.eligible[ix],data.phase[ix],
                                data.fill_contiguous[ix],*head,opening,cfg.initial_equity,cfg.minimum_equity,cfg.max_leverage,.25,k)
                        if anchor=="spell_10000":states[key]=opening+net
                        action_rows.append(pd.DataFrame(dict(day=day,available_ms=h.available_ms,anchor=anchor,rule=rule,wait_rule=wait,position=acts)))
                        frames.append(dict(model=name,day=day,week=week,wait_rule=wait,anchor=anchor,rule=rule,net=net,turnover=units,
                            entries=opens,opening_equity=opening,fixed_reference_day=day in known_parent))
    path=OUT/"models"/name
    pd.DataFrame(source_check).to_csv(path/"parity.csv",index=False)
    a=pd.concat(action_rows,ignore_index=True)
    a.to_parquet(path/"actions.parquet",index=False,compression="zstd")
    dates=pd.DataFrame(frames)
    # Where native command paths from the earlier experiment exist, the normal
    # order delay must recover the same cash and observed days.
    earlier=DEST/"paper_transfer"/name/"daily.csv"
    older=DEST/"hysteresis"/(name if family else "exact_"+name)
    tests=[]
    if earlier.is_file():
        reference=pd.read_csv(earlier)
        tests.append(reference[["anchor","day","rule","net"]])
    elif (older/"continuous_daily.csv").is_file():
        for file,source,anchor in (("actor_daily.csv","start_10000","daily_10000"),("continuous_daily.csv","spell_start_10000","spell_10000")):
            r=pd.read_csv(older/file).query("rt==0.25")
            r=r[r.anchor.eq(source)&r.rule.isin(["unmodified","fixed_0225"])].assign(anchor=anchor).rename(columns={"spot":"net"})
            tests.append(r[["anchor","day","rule","net"]])
    if tests:
        test=dates[dates.wait_rule.eq("fixed_0")].merge(pd.concat(tests),on=["day","anchor","rule"],validate="one_to_one",suffixes=("","_before"))
        assert len(test)==80
        np.testing.assert_allclose(test.net,test.net_before,atol=1e-6,rtol=0,equal_nan=True)
    return dates


def run_models(keys):
    m=market()
    for name,seed,cost,family in datasets():
        if keys and name not in keys:continue
        path=OUT/"models"/name
        if (path/"daily.csv").exists():continue
        path.mkdir(exist_ok=True,parents=True)
        groups=[actor_tables(name,seed,cost,family,m)]
        for policy in POLICIES if name=="seed31_oneway0.1" else ("enriched_adaptive",):
            archive=commands(policy,SCRATCH/name)
            table=unchanged_orders(name,archive,m)
            table["rule"]=policy
            if name=="seed31_oneway0.1" and policy=="enriched_adaptive":
                old=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
                z=table[table.wait_rule.eq("fixed_0")].merge(old,on="day",validate="one_to_one")
                np.testing.assert_allclose(z.net,z["spot_rt_0.25"],atol=1e-6,rtol=0,equal_nan=True)
            groups.append(table)
        pd.concat(groups,ignore_index=True).to_csv(path/"daily.csv",index=False)
        print(name,"verified",flush=True)


def summary():
    d=pd.concat([pd.read_csv(p) for p in sorted((OUT/"models").glob("*/daily.csv"))],ignore_index=True)
    fixed=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
    dates=set(fixed.loc[fixed.spot_rt_0.notna(),"day"])
    stats=[]
    for (model,anchor,rule),panel in d.groupby(["model","anchor","rule"]):
        for label,section in (("all20",panel),("common16",panel[panel.day.isin(dates)])):
            all_fixed=section[section.wait_rule.isin(RULES[:5])].groupby("day").net.count()
            all_five=set(all_fixed.index[all_fixed.eq(5)])
            base=section[section.wait_rule.eq("fixed_0")][["day","net"]].rename(columns={"net":"baseline"})
            for wait,frame in section.groupby("wait_rule"):
                known=frame.dropna(subset=["net"])
                joint=known.merge(base,on="day",validate="one_to_one").dropna(subset=["baseline"])
                full=known.groupby("week").net.agg(["size","sum"])
                full=full.loc[full["size"].eq(5),"sum"]
                lo,hi=med_bounds(full,4)
                constant=known[known.day.isin(all_five)]
                stats.append(dict(model=model,anchor=anchor,rule=rule,scope=label,wait=wait,known=len(known),sum=known.net.sum(min_count=1),
                    turnover=known.turnover.sum(),entries=known.entries.sum(),positive=known.net.gt(1e-8).sum(),
                    full_weeks=len(full),calendar_median_low=lo,calendar_median_high=hi,
                    joint=len(joint),joint_sum=joint.net.sum(min_count=1),same_baseline=joint.baseline.sum(min_count=1),
                    delta=(joint.net-joint.baseline).sum(min_count=1),better=(joint.net-joint.baseline).gt(1e-7).sum(),
                    all_fixed_common=len(constant),all_fixed_common_sum=constant.net.sum(min_count=1)))
    pd.DataFrame(stats).to_csv(OUT/"summary.csv",index=False)
    d.to_csv(OUT/"all_days.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--keys",nargs="*")
    args=parser.parse_args()
    run_models(args.keys)
    summary()
