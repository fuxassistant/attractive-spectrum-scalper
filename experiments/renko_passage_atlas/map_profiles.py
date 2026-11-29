"""Describe the $8 race for pre-defined reversal types on the 44 evaluation weeks."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_results/renko_passage_atlas"
OLD = ROOT / "research_results/gc_session_trend_20261124/data/opportunities.parquet"
LEDGER = ROOT / "research_results/gc_weekly_sequence_20261124/evaluation/ledger.parquet"


def main():
    x = pd.read_parquet(OUT/"map_features.parquet")
    x = x.merge(pd.read_parquet(OLD,columns=["origin_id","side","scale","family","segment_start"]),
                on="origin_id",validate="one_to_one")
    x = x.merge(pd.read_parquet(OUT/"paths.parquet"),on="origin_id",validate="one_to_one")
    warm = x[x.date<"2025-11-03"]
    assert len(warm) == 4003
    cuts=warm.groupby(["scale","family"]).prior_seconds.median().rename("duration_cut")
    rates=warm.groupby(["scale","family"]).prior_efficiency.median().rename("efficiency_cut")
    x=x.join(cuts,on=["scale","family"]).join(rates,on=["scale","family"])
    x=x.merge(pd.read_parquet(LEDGER,columns=["origin_id","week","session_bucket"]),
              on="origin_id",validate="one_to_one")
    assert len(x)==44200
    events=pd.read_parquet(OUT/"map_events.parquet",columns=["date","symbol","segment_start","scale","available_ns"])
    keys=["date","symbol","segment_start","scale"]
    events=events.sort_values("available_ns")
    second=events.loc[events.groupby(keys).cumcount().eq(1),keys+["available_ns"]].rename(columns={"available_ns":"second_turn_ns"})
    x=x.merge(second,on=keys,how="left",validate="many_to_one")
    left_limited=x.second_turn_ns.isna() | x.signal_ns.lt(x.second_turn_ns)
    pd.DataFrame(dict(origin_id=x.origin_id,left_limited_previous_run=left_limited)).to_parquet(OUT/"map_origin_coverage.parquet",index=False)
    x["earlier_bricks"]=pd.cut(x.prior_bricks,[0,1,3,np.inf],labels=["one","two_three","four_plus"])
    x["turn_print"]=np.where(x.confirm_batch.eq(1),"one_body","multiple_at_one_quote")
    x["earlier_duration"]=np.where(x.prior_seconds.le(x.duration_cut),"shorter","longer")
    x["earlier_efficiency"]=np.where(x.prior_efficiency.le(x.efficiency_cut),"lower","higher")
    x["map_nearby"]=x.poi_within1_scales.astype(int).astype(str)
    x["entry_reversal_count"]=np.where(x.scale.eq(2),x.turn_s2_bodies,x.turn_s5_bodies)
    x["at_entry"]=np.select([x.entry_reversal_count.eq(2),x.entry_reversal_count.eq(3)],["two","three"],default="four_plus")
    x["all"]="all"
    x["previous_coverage"]=np.where(left_limited,"starts_at_grid_anchor","previous_pivot_present")
    assert x.entry_reversal_count.min()>=2
    # Compare contacts within the same week, mechanic and session before aggregating.
    x["observed"]=x.race8_15.ne("UNKNOWN")
    x["made_one"]=x.race8_15.isin(["LONG","SHORT"])
    x["is_follow"]=x.race8_15.eq(np.where(x.side.eq(1),"LONG","SHORT"))
    x["either"]=x.made_one.where(x.observed,np.nan).astype(float)
    x["follow_first"]=x.is_follow.where(x.made_one,np.nan).astype(float)
    strata=["week","scale","family","session_bucket"]
    x["typical_either"]=x.groupby(strata).either.transform("mean").where(x.observed)
    x["typical_follow"]=x.groupby(strata).follow_first.transform("mean").where(x.made_one)
    winner=np.where(x.race8_15.eq("LONG"), x.long_hit8_ns,x.short_hit8_ns)
    x["winner_seconds"]=np.where(x.made_one,(winner-x.entry_ns)/1e9,np.nan)
    summary=[]
    for key in ["all","earlier_bricks","turn_print","earlier_duration","earlier_efficiency","map_nearby","at_entry","previous_coverage"]:
        for name,g in x.groupby(key,observed=True):
            summary.append(dict(group=key,kind=name,n=len(g),dates=g.date.nunique(),known=int(g.observed.sum()),
               observed_hit=int(g.made_one.sum()),either=g.either.mean(),first_in_turn=g.follow_first.mean(),
               winner_seconds=g.winner_seconds.median(),within_either_pp=100*(g.either-g.typical_either).mean(),
               within_first_pp=100*(g.follow_first-g.typical_follow).mean()))
    out=pd.DataFrame(summary)
    out.to_csv(OUT/"map_profiles.csv",index=False)
    print(out.round(3).to_string(index=False))
    thresholds=pd.concat([cuts,rates],axis=1)
    thresholds.to_csv(OUT/"map_warmup_cuts.csv")


if __name__=="__main__":
    main()
