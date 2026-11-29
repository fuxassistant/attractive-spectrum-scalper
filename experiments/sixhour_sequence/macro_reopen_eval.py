"""Evaluate first re-admission time and the still-ahead 30-second executable risk."""
import numpy as np
import pandas as pd

from .dataset import OUT
from .macro_eval import accounts
from .macro_schedule import DISCOVERY


def run():
    p=pd.read_parquet(OUT/"macro_reopen_windows.parquet")
    q=[]
    for (rule,source_day),g in p.groupby(["rule","source_day"]):
        actual=g[g.schedule.eq("actual")]
        if not len(actual):continue
        real=actual.iloc[0]
        for ctrl,z in [("same_day",g[g.schedule.isin(["earlier60","later60","earlier120","later120"])]),
                       ("same_clock_week",g[g.schedule.isin(["previous7","next7","previous14","next14"])])]:
            supported=z[z.ready&~z.gap_before_decision]
            q.append(dict(rule=rule,source_day=source_day,control=ctrl,real_ready=real.ready,
                contiguous=not real.gap_before_decision,real_seconds=real.seconds,
                available_controls=len(z),ready_controls=len(supported),control_seconds=supported.seconds.median()))
    pd.DataFrame(q).to_csv(OUT/"macro_reopen_paired_dates.csv",index=False)
    rows=[]
    for set_name,g in [("all",p),("exclude_discovery",p[~p.source_day.isin(DISCOVERY)])]:
        for source,z in [("actual",g[g.schedule.eq("actual")]),
                         ("same_day",g[g.schedule.isin(["earlier60","later60","earlier120","later120"])]),
                         ("same_clock_week",g[g.schedule.isin(["previous7","next7","previous14","next14"])])]:
            fixed=z[z.rule.eq("fixed60")][["source_day","schedule","ready","gap_before_decision",
                         "post_midrange","post_max_spread","post_max_100ms_roundtrip_loss"]]
            for rule,v in z.groupby("rule"):
                sub=v[v.ready&~v.gap_before_decision]
                s=sub.merge(fixed,on=["source_day","schedule"],suffixes=("","_fixed"))
                s=s[s.ready_fixed&~s.gap_before_decision_fixed].dropna(subset=[
                    "post_max_100ms_roundtrip_loss","post_max_100ms_roundtrip_loss_fixed"])
                stats=dict(set_name=set_name,source=source,rule=rule,windows=len(v),ready=v.ready.sum(),
                           ready_contiguous=len(sub),before_minute=sub.seconds.lt(60).sum(),after_minute=sub.seconds.gt(60).sum(),
                           wait_median=sub.seconds.median(),wait_p90=sub.seconds.quantile(.9),
                           wait_min=sub.seconds.min(),wait_max=sub.seconds.max(),pair_next30=len(s))
                for metric in ["midrange","max_spread","max_100ms_roundtrip_loss"]:
                    a=s["post_"+metric];b=s["post_"+metric+"_fixed"]
                    stats.update({metric+"_after_state":a.median(),metric+"_after_minute":b.median(),
                                  metric+"_median_paired_diff":(a-b).median(),
                                  metric+"_state_lower":int((a<b-1e-8).sum())})
                rows.append(stats)
    pd.DataFrame(rows).to_csv(OUT/"macro_reopen_summary.csv",index=False)
    accounts("macro_reopen_changes.parquet",["spread5","spread_range5"],"macro_reopen")


if __name__=="__main__":run()
