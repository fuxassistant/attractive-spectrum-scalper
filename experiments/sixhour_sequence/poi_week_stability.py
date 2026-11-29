"""Distinguish a change in typical weekly level from the typical paired weekly change."""
import numpy as np
import pandas as pd
from .dataset import OUT
from .robust_summary import adjacent_bootstrap


def run():
    rows=[]
    for cadence,tag in [("frozen",""),("weekly","_weekly"),("daily_rank20","_daily_rank20")]:
        w=pd.read_csv(OUT/("poi_quote_risk"+tag+"_account_weeks.csv"))
        chosen=w[w.arm.isin(["baseline","risk_veto"])]
        for (system,split),g in chosen.groupby(["system","split"]):
            by=g.pivot(index="week",columns="arm",values="cash").dropna().sort_index()
            delta=by.risk_veto-by.baseline
            if not len(delta):continue
            original=by.risk_veto.median()-by.baseline.median()
            delete=[]
            for index in by.index:
                subset=by.drop(index)
                if len(subset):delete.append(subset.risk_veto.median()-subset.baseline.median())
            week=pd.PeriodIndex(by.index,freq="W-SUN").start_time
            selected=by[["risk_veto","baseline"]].to_numpy()
            bounds=adjacent_bootstrap(selected,week)
            rows.append(dict(system=system,split=split,cadence=cadence,weeks=len(by),level_change=original,
                paired_median_change=delta.median(),weeks_better=(delta>1e-8).sum(),
                weeks_worse=(delta< -1e-8).sum(),weeks_tied=(abs(delta)<=1e-8).sum(),sum_full_week_delta=delta.sum(),
                best_week=delta.idxmax(),best_week_gain=delta.max(),known_full_gain_without_best=delta.sum()-delta.max(),
                leave_one_min=min(delete) if delete else np.nan,leave_one_max=max(delete) if delete else np.nan,
                bootstrap_lo=bounds.get("lo",np.nan),bootstrap_hi=bounds.get("hi",np.nan)))
    pd.DataFrame(rows).to_csv(OUT/"poi_quote_risk_week_stability.csv",index=False)


if __name__=="__main__":run()
