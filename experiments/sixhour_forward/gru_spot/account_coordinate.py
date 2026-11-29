"""Separate native account constraints from the GRU account coordinate and Q hurdle."""
import argparse
from itertools import product

import numpy as np
import pandas as pd

from experiments.sixhour_lab.legacy import SCRATCH
from .actor import run_native
from .contexts import BOOK_FIELDS, weekly_context
from .market import DEST, commands
from .threshold_audit import med_bounds


def run(source, cache, tag):
    destination=DEST/"account_coordinate"/tag
    destination.mkdir(exist_ok=True,parents=True)
    old=commands("enriched_adaptive",SCRATCH/"seed31_oneway0.225").groupby("day").equity_before.first()
    states={}
    starts={}
    daily=[]
    traces=[]
    choices=("actual","week_open","constant_10000")
    for data,cfg,week,frame,ids,emb,head in weekly_context(.225,31,source_dir=source,cache_dir=cache,training_encoder=True):
        for day,g in frame.groupby("day"):
            idx=g.index.to_numpy()
            ix=ids[idx]
            args=(emb[idx],g[BOOK_FIELDS].to_numpy(float),data.eligible[ix],data.phase[ix],data.fill_contiguous[ix],*head)
            spell="2026-07-27" if day<"2026-08-31" else "2026-08-31"
            for anchor,opening in (("own_source",g.equity_before.iloc[0]),("common_old_source",old.loc[day]),
                                   ("common_8000",8000.),("common_10000",10000.),("common_12000",12000.)):
                for h,c in product(choices,repeat=2):
                    key=(spell,anchor,h,c)
                    start=states.get(key,float(opening))
                    first=starts.setdefault((week,key),start)
                    values={"constant_10000":10000.,"week_open":first,"actual":0.}
                    cash=np.nan
                    units=entries=stale=gaps=0
                    actions=np.full(len(g),9,np.int8)
                    if np.isfinite(start):
                        cash,units,entries,stale,gaps,_,actions=run_native(
                            *args,start,cfg.initial_equity,cfg.minimum_equity,cfg.max_leverage,.25,
                            .225,None,values[h],values[c])
                    states[key]=start+cash
                    daily.append(dict(week=week,day=day,spell=spell,anchor=anchor,head=h,hurdle=c,
                        week_equity=first,start_equity=start,end_equity=states[key],net=cash,
                        turnover=units,entries=entries,stale=stale,held_gaps=gaps,clocks=np.sum(actions!=9)))
                    traces.append(pd.DataFrame(dict(available_ms=g.available_ms,day=day,week=week,anchor=anchor,
                        head=h,hurdle=c,position=pd.array([None if v==9 else v for v in actions],dtype="Int8"))))
    d=pd.DataFrame(daily)
    d.to_csv(destination/"daily.csv",index=False)
    a=pd.concat(traces,ignore_index=True)
    a.to_parquet(destination/"actions.parquet",index=False,compression="zstd")
    # Validate default real-account replay and strict transfer under fixed decision coordinates.
    legacy=pd.read_csv(DEST/"hysteresis"/tag/"continuous_daily.csv").query("rule=='fixed_0225' and rt==0.25")
    for anchor,earlier in (("common_10000","spell_start_10000"),("own_source","source_spell_open_equity")):
        latest=d[(d.anchor==anchor)&(d["head"]=="actual")&(d.hurdle=="actual")].set_index("day").sort_index()
        base=legacy[legacy.anchor.eq(earlier)].set_index("day").sort_index()
        np.testing.assert_allclose(latest.net,base.spot,atol=1e-8,rtol=0,equal_nan=True)
        np.testing.assert_array_equal(latest.turnover,base.turnover)
    portable=a[(a["head"]=="constant_10000")&(a.hurdle=="constant_10000")].pivot(
        index="available_ms",columns="anchor",values="position")
    for col in portable:
        pd.testing.assert_series_equal(portable[col],portable["common_10000"],check_names=False)
    summary=[]
    for (anchor,h,c),part in d.groupby(["anchor","head","hurdle"]):
        known=part.dropna(subset=["net"])
        w=known.groupby("week").net.agg(["size","sum"])
        ws=w.loc[w["size"].eq(5),"sum"]
        low,high=med_bounds(ws,4)
        base=a[(a.anchor==anchor)&(a["head"]=="actual")&(a.hurdle=="actual")][["available_ms","position"]]
        policy=a[(a.anchor==anchor)&(a["head"]==h)&(a.hurdle==c)][["available_ms","position"]]
        aligned=policy.merge(base,on="available_ms",validate="one_to_one",suffixes=("","_actual")).dropna()
        baseline=d[(d.anchor==anchor)&(d["head"]=="actual")&(d.hurdle=="actual")][["day","net"]]
        joint=known.merge(baseline,on="day",suffixes=("","_actual"),validate="one_to_one").dropna(subset=["net_actual"])
        summary.append(dict(anchor=anchor,head=h,hurdle=c,known_days=len(known),known_sum=known.net.sum(),
            complete_total=part.net.sum(min_count=20),positive_days=known.net.gt(1e-8).sum(),
            turnover=known.turnover.sum(),entries=known.entries.sum(),complete_weeks=len(ws),
            calendar_median_low=low,calendar_median_high=high,common_action_clocks=len(aligned),
            changed_actions=(aligned.position!=aligned.position_actual).sum(),joint_days=len(joint),
            joint_net=joint.net.sum(),joint_actual=joint.net_actual.sum(),
            joint_delta=(joint.net-joint.net_actual).sum(),joint_better=(joint.net-joint.net_actual).gt(1e-8).sum()))
    pd.DataFrame(summary).to_csv(destination/"summary.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source")
    parser.add_argument("--cache")
    parser.add_argument("--tag",required=True)
    args=parser.parse_args()
    run(args.source,args.cache,args.tag)
