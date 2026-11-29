"""Rebuild three blocked-trade accounts and the daily cutoff using only preceding dates."""
import json
import numpy as np
import pandas as pd
from .dataset import OUT
from .evaluate import select_account
from .macro_compute import calendar
from .poi_quote_risk_accounts import systems
from .poi_quote_risk_fit import FLOOR,TARGETS


def run():
    periods=calendar()
    all_days=periods.day.tolist()
    active=periods[periods.day.ge(FLOOR)]
    forecasts=pd.read_parquet(OUT/"poi_quote_risk_predictions.parquet")
    base=forecasts[forecasts.model.eq("main")&forecasts.target.eq(TARGETS[0])]
    thresholds=pd.read_csv(OUT/"poi_quote_risk_daily_rank20_thresholds.csv")
    counts=0;nulls=0;accounts=0
    for cadence,suffix in [("frozen",""),("weekly","_weekly"),("daily_rank20","_daily_rank20")]:
        mode="frozen" if cadence=="daily_rank20" else cadence
        f=base[base.cadence.eq(mode)].copy()
        if cadence=="daily_rank20":
            for r in thresholds.itertuples():
                j=all_days.index(r.day)
                past=all_days[max(j-20,0):j]
                raw=f[f.stage.eq(r.stage)&f.day.isin(past)].p.dropna()
                assert len(raw)==r.known_scores and r.last_prior==past[-1]<r.day
                assert len(raw)>=40
                expected=float(np.quantile(raw,.9))
                np.testing.assert_allclose(expected,r.cutoff,atol=1.e-10)
                f.loc[f.stage.eq(r.stage)&f.day.eq(r.day),"gate"]=expected
                counts+=1
        ds=pd.read_parquet(OUT/("poi_quote_risk"+suffix+"_account_days.parquet"))
        for name,(stage,raw) in systems().items():
            rows=raw[raw.day.ge(FLOOR)].merge(f[f.stage.eq(stage)][["id","p","gate"]],
                                              on="id",validate="one_to_one")
            expect,days=select_account(rows[~rows.p.gt(rows.gate)],active.day,"X")
            actual=ds[ds.system.eq(name)&ds.arm.eq("risk_veto")].set_index("day").loc[days.index]
            np.testing.assert_allclose(actual.cash,days.cash,atol=1e-7,equal_nan=True)
            np.testing.assert_array_equal(actual.orders,days.orders)
            accounts+=len(days)
            rnd=ds[ds.system.eq(name)&ds.arm.str.startswith("null_")].set_index("day")
            np.testing.assert_array_equal(rnd.veto,actual.loc[rnd.index,"veto"])
            nulls+=len(rnd)
    (OUT/"poi_quote_risk_policy_verification.json").write_text(json.dumps(dict(
        threshold_rebuilds=counts,dated_cash_and_order_rebuilds=accounts,daily_equal_random_vetoes=nulls
    ),indent=2),encoding="utf8")


if __name__=="__main__":run()
