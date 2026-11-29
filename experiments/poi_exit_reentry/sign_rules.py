"""Can the sign of the parent mark alone select an exit intervention out of time?"""
from itertools import product
import json

import numpy as np
import pandas as pd

from .policy import ACTIONS, HORIZONS, LABELS, OUT, horizon_data, ledger, summary
from experiments.poi_route_risk.prepare import clock


def grade_sign(g,h,loss,profit):
    action = np.select([g.parent_cash<0,g.parent_cash>0],[loss,profit],default="close")
    m = ledger(g,action,h)
    stats = summary(m)
    # Paired deltas under the explicit displayed-size rule, on its own support.
    delayed = g.parent_cash+g.close_inc
    top = m.l1_trade_total-delayed
    stats["l1_pairs"] = int(top.notna().sum())
    stats["l1_delta"] = top.sum()
    daily = m.groupby("date").vs_delayed.sum()
    stats["best_day"] = daily.max()
    stats["excess_without_best_day"] = stats["sum_vs_delayed"]-daily.max()
    return m,stats


def main():
    origins = pd.read_parquet(OUT/"origins.parquet")
    origins = origins[origins.joint_favorable|origins.cal_joint_favorable].copy()
    origins["ny_close"] = origins.date.map({day:clock(day,"17:00","America/New_York") for day in origins.date.unique()})
    paths = pd.read_parquet(OUT/"replay.parquet",columns=["origin_id","horizon_min","direction",*LABELS])
    grid = []
    for h in HORIZONS:
        f = horizon_data(origins,paths,h)
        for flag,phase in (("cal_joint_favorable","cal"),("joint_favorable","test")):
            g = f[f[flag]].sort_values("decision_ns")
            for loss,profit in product(ACTIONS,repeat=2):
                _,v = grade_sign(g,h,loss,profit)
                grid.append(dict(h=h,phase=phase,loss=loss,profit=profit,**v))
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT/"sign_grid.csv",index=False)
    # Freeze horizon and mapping by excess R on April-May only. Report stability separately.
    cal = grid[(grid.phase=="cal") & (grid.extensions>=20)]
    sort = ["mean_vs_delayed_R","h","loss","profit"]
    selected = cal.sort_values(sort,ascending=[False,True,True,True]).iloc[0]
    strict = cal[cal.ci_lo_R>0].sort_values(sort,ascending=[False,True,True,True])
    trials = [("cal_best",selected)]
    if not strict.empty:
        trials.append(("cal_strict",strict.iloc[0]))
    else:
        trials.append(("cal_strict",grid[(grid.phase=="cal")&(grid.loss=="close")&(grid.profit=="close")].iloc[0]))
    # Report the intuitive one-hour combinations regardless of ranking.
    for loss,profit in (("reverse","hold"),("reverse","add"),("add","hold"),("add","add")):
        trials.append(("one_hour_"+loss+"_"+profit,grid[(grid.phase=="cal")&(grid.loss==loss)&
                      (grid.profit==profit)&(grid.h==60)].iloc[0]))
    selected_rows,month_rows = [],[]
    for name,r in trials:
        h = int(r.h)
        f = horizon_data(origins,paths,h)
        for phase,flag in (("cal","cal_joint_favorable"),("test","joint_favorable")):
            g = f[f[flag]].sort_values("decision_ns")
            m,stats = grade_sign(g,h,r.loss,r.profit)
            selected_rows.append(dict(rule=name,h=h,loss=r.loss,profit=r.profit,phase=phase,**stats))
            for mon,group in m.groupby(m.date.str[:7]):
                month_rows.append(dict(rule=name,phase=phase,month=mon,n=len(group),known=group.vs_delayed.count(),
                                       sum_vs_delayed=group.vs_delayed.sum(),known_cash=group.trade_total.sum()))
    pd.DataFrame(selected_rows).to_csv(OUT/"sign_selected.csv",index=False)
    pd.DataFrame(month_rows).to_csv(OUT/"sign_months.csv",index=False)
    print(json.dumps(dict(cal_best=[int(selected.h),selected.loss,selected.profit],
                          configurations=len(cal),strict_candidates=len(strict))))


if __name__=="__main__":
    main()
