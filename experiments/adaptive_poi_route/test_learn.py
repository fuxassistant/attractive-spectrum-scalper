import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.learn import ARMS, CAL_START, fit_predict, replay, threshold_actions, week_interval


def test_capacity_uses_fills_and_reserves_uncertain_rest_of_day():
    x = pd.DataFrame({
        "candidate_id": list("abcd"), "day": ["2026-07-01"] * 3 + ["2026-07-02"],
        "signal_ns": [10, 19, 25, 110], "close_ns": [90, 90, 90, 190],
        "split": ["test"] * 4, "side": [1] * 4,
    })
    outcomes = pd.DataFrame({
        "candidate_id": list("abcd"), "arm": ["fixed_15"] * 4,
        "known": [False, True, True, True], "status": ["GAP", "TARGET", "STOP", "TARGET"],
        "pnl": [np.nan, 5, -2, 1], "entry_ns": [11, 20, 26, 111], "exit_ns": [-1, 22, 30, 120],
    }).set_index(["candidate_id", "arm"])
    ledger = replay(x, outcomes, ["fixed_15"] * 4)
    assert ledger.candidate_id.tolist() == ["a", "d"]
    assert ledger.pnl.isna().sum() == 1
    outcomes.loc[("a", "fixed_15"), ["known", "pnl", "exit_ns"]] = [True, 1., 25]
    ledger = replay(x, outcomes, ["fixed_15"] * 4)
    assert ledger.candidate_id.tolist() == ["a", "c", "d"]


def test_selective_gate_ignores_unavailable_arms_and_ties_to_wait():
    predictions = pd.DataFrame({"fixed_15": [0., -.1, .2], "poi_clock": [np.nan, .5, np.nan]})
    assert threshold_actions(predictions, 0.).tolist() == ["WAIT", "poi_clock", "fixed_15"]
    assert threshold_actions(predictions, np.inf).tolist() == ["WAIT", "WAIT", "WAIT"]


def test_week_interval_preserves_common_daily_unit():
    dates = pd.date_range("2026-06-01", periods=35, freq="D")
    values = pd.Series(2., index=dates.strftime("%Y-%m-%d"))
    assert week_interval(values) == (2., 2., 5)


def test_weights_ignore_late_maturity_and_all_post_training_outcomes():
    days = [f"2026-03-{j % 10 + 1:02d}" for j in range(45)] + ["2026-04-20", "2026-06-01"]
    t = pd.DatetimeIndex(days, tz="UTC").asi8
    x = pd.DataFrame(dict(day=days, candidate_id=list(range(len(days))),
                    signal_ns=t, close_ns=t + 10**12, next_clock_ns=t + 10**12))
    measures = ("poi_target shifted_target side attempt accept_seconds night_width distance_edge "
                "minutes_from_london minutes_to_clock x_range5_usd x_efficiency5 x_utc_change_atr "
                "x_london_change_atr spread x_spread_churn_s x_renko2_net_5m x_dwell5_s "
                "poi_distance guard_distance poi_days")
    for key in measures.split():
        x[key] = 1.
    x["attempt"] = 1 + np.arange(len(x)) % 4
    y = x[["candidate_id", "signal_ns"]].merge(pd.DataFrame({"arm": ARMS}), how="cross")
    y["known"] = True
    y["pnl"] = np.sin(y.candidate_id + y.arm.factorize()[0])
    y["exit_ns"] = y.signal_ns + 10**10
    late_settlement = pd.Timestamp(CAL_START, tz="UTC").value
    y.loc[y.candidate_id == 2, "exit_ns"] = late_settlement
    y = y.set_index(["candidate_id", "arm"])
    clean, q = fit_predict(x, y)
    changed = y.copy()
    changed.loc[changed.exit_ns >= late_settlement, "pnl"] = 10**8
    replica, rq = fit_predict(x, changed)
    assert all(spec["n"] == 44 for spec in clean.values())
    assert clean == replica
    np.testing.assert_array_equal(q, rq)
