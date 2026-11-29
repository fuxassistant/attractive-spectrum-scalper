"""Assess richer cost forecasts against an equally aged unconditional quantile and past clock."""
import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from .legacy import RESULT
from .legacy_gc import DEST
from .legacy_native_margin import run


def build():
    d=pd.read_parquet(DEST/"switch_cost_audit.parquet")
    source=d.sort_values("available_ms").reset_index(drop=True)
    source["pooled_q80"]=source.halfspread
    source["recent_typical_forecast"]=source.halfspread
    for week,part in source.groupby("week"):
        t=week.value//1000000
        old=source[(source.mature_ms<t)&(source.mature_ms>=t-56*86400000)&source.target.notna()]
        if old.day.nunique()<10:
            continue
        source.loc[part.index,"pooled_q80"]=old.target.quantile(.8)
        source.loc[part.index,"recent_typical_forecast"]=old.q80_quote_renko_flow.median()
    columns=["available_ms","q80_quote","q80_quote_renko_flow","q80_prior_week","pooled_q80","recent_typical_forecast"]
    file=DEST/"switch_cost_controls.parquet"
    source[columns].to_parquet(file,index=False)
    results=[]
    index=np.random.default_rng(84920)
    for split,start,stop in (("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),
                             ("september","2026-09-02","2026-09-10")):
        g=source[source.day.between(start,stop)&source.target.notna()]
        for reference in ("q80_quote","q80_prior_week","pooled_q80","recent_typical_forecast"):
            targets=g[["target","q80_quote_renko_flow",reference,"week"]].dropna().copy()
            for col in ("q80_quote_renko_flow",reference):
                e=targets.target-targets[col]
                targets[col]=np.maximum(.8*e,-.2*e)
            targets["gain"]=targets[reference]-targets.q80_quote_renko_flow
            w=targets.groupby("week").gain.agg(["sum","size"])
            draws=index.integers(len(w),size=(2000,len(w)))
            gains=w["sum"].to_numpy()[draws].sum(1)/w["size"].to_numpy()[draws].sum(1)
            results.append(dict(split=split,reference=reference,clocks=len(targets),observed_weeks=len(w),
                 pinball_gain=targets.gain.mean(),week_cluster_lo=np.quantile(gains,.025),
                 week_cluster_hi=np.quantile(gains,.975),weeks_improved=(w["sum"]>0).sum()))
    pd.DataFrame(results).to_csv(DEST/"switch_cost_increment.csv",index=False)
    return file


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--until",required=True)
    parser.add_argument("--keys",nargs="+",default=["seed31_oneway0.225","correctday_seed31_oneway0.225"])
    args=parser.parse_args()
    due=datetime.fromisoformat(args.until)
    panel=build()
    depth=RESULT.parents[1]/"sixhour_exit/legacy_depth/schedule_depth.parquet"
    for key in args.keys:
        for mode in ("daily_clock","spell_clock"):
            run(31,.225,due,depth_path=depth,tag="cost_control_"+mode,source_key=key,
                account_mode=mode,published_costs=panel)
