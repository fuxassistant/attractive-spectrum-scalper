"""Price the activity gate, predicted side and constant-side controls at matched openings."""
import json
import numpy as np
import pandas as pd
from .dataset import OUT
from .evaluate import select_account,weekly_view
from .macro_compute import calendar
from .poi_quote_risk_fit import FLOOR


def run():
    p=pd.read_parquet(OUT/"poi_passage_predictions.parquet")
    p=p[p.model.eq("poi_flow") & p.radius.eq(3) & p.horizon.isin(["sec120","brick6","landmark"])]
    keys=["id","stage","horizon"]
    anyp=p[p.task.eq("any")][keys+["p","train_q75"]].rename(columns={"p":"activity"})
    side=p[p.task.eq("plus_first_given_hit")][keys+["p"]].rename(columns={"p":"direction"})
    old=pd.read_parquet(OUT/"poi_passage_targets.parquet",columns=keys+["radius","signal","side"])
    old=old[old.radius.eq(3)][keys+["signal","side"]]
    cost=pd.read_parquet(OUT/"poi_passage_executable.parquet")
    costs=cost[cost.radius.eq(3)&cost.horizon.isin(["sec120","brick6","landmark"])]
    merged=costs.merge(anyp,on=keys,validate="one_to_one").merge(side,on=keys,validate="one_to_one").merge(old,on=keys,validate="one_to_one")
    archive=pd.read_parquet(OUT/"touch_races.parquet")
    archive=archive[archive.radius.eq(3)&archive.anchor.isin(["original","actual_mid"])].copy()
    archive["stage"]=archive.anchor.map({"original":"initial","actual_mid":"touch"})
    prior=merged[merged.horizon.eq("landmark")].merge(archive[["id","stage","continuation","recoil","end"]],
                                                     on=["id","stage"],validate="one_to_one")
    for new,original in [("net_toward","continuation"),("net_away","recoil")]:
        np.testing.assert_allclose(prior[new],prior[original],atol=1e-7,equal_nan=True)
    np.testing.assert_array_equal(prior.order_end,prior.end)
    valid=merged[merged.mid_state.ne(-2)].copy()
    cal=calendar()
    eval_days=cal[cal.day.ge(FLOOR)].set_index("day")
    accounts=[];day_rows=[]
    for (stage,horizon),g in valid.groupby(["stage","horizon"]):
        g=g.assign(endX=g.order_end)
        for gate,trade in [("all",g),("activity_q75",g[g.activity.gt(g.train_q75)])]:
            portfolios={}
            ledgers={}
            for action,v in [("toward",trade.net_toward),("away",trade.net_away),
                     ("coin",.5*(trade.net_toward+trade.net_away)),
                     ("forecast",np.where(trade.direction>=.5,trade.net_toward,trade.net_away))]:
                ledger,daily=select_account(trade.assign(pnlX=v),eval_days.index,"X")
                ledgers[action]=ledger
                portfolios[action]=daily
                day_rows.append(daily.reset_index().assign(stage=stage,horizon=horizon,gate=gate,action=action))
            for action in portfolios:
                assert ledgers[action].id.tolist()==ledgers["toward"].id.tolist()
            np.testing.assert_allclose(portfolios["coin"].cash,(portfolios["toward"].cash+portfolios["away"].cash)/2,
                                       atol=1e-7,equal_nan=True)
            for split,dates in [("all",eval_days),*list(eval_days.groupby("split"))]:
                chosen=ledgers["forecast"].merge(trade[["id","direction","mid_state"]],on="id",validate="one_to_one")
                chosen=chosen[chosen.day.isin(dates.index)]
                resolved=chosen[chosen.mid_state.gt(0)]
                good=resolved.mid_state.isin([1,3])==resolved.direction.ge(.5)
                for action,days in portfolios.items():
                    d=days.loc[dates.index]
                    w=weekly_view(d)
                    strict=w[w.full_calendar].dropna(subset=["cash"])
                    accounts.append(dict(stage=stage,horizon=horizon,gate=gate,action=action,split=split,
                        calendar=len(d),known=d.cash.count(),orders=d.orders.sum(),median_daily_orders=d.orders.median(),
                        active_dates=d.orders.gt(0).sum(),dates_ge2=d.orders.ge(2).sum(),settled_cash=d.cash.sum(),
                        positive_days=d.cash.gt(1e-8).sum(),weeks=len(strict),weekly_median=strict.cash.median(),
                        positive_weeks=strict.cash.gt(1e-8).sum(),resolved_directional=len(good),
                        forecast_correct=int(good.sum()),forecast_toward=int(chosen.direction.ge(.5).sum())))
    pd.DataFrame(accounts).to_csv(OUT/"poi_passage_accounts.csv",index=False)
    pd.concat(day_rows,ignore_index=True).to_parquet(OUT/"poi_passage_account_days.parquet",index=False)
    (OUT/"poi_passage_account_verification.json").write_text(json.dumps(dict(
        exact_prior_economic_rows=len(prior),all_fills_equal_across_four_sides=True,
        coin_equals_average_opposite_ports=True)),encoding="utf8")


if __name__=="__main__":run()
