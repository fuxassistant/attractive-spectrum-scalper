import numpy as np
import pandas as pd
import pytest

from experiments.poi_stall_transfer import accounts


def inputs():
    return pd.DataFrame({
        "date": ["2026-09-01"] * 4 + ["2026-09-02"],
        "decision_ns": [100, 180, 220, 450, 700],
        "parent_exit_ns": [143, 210, -1, 470, 719],
        "parent_cash": [1., 100., np.nan, 12., .3],
        "hold_exit_ns": [200, 210, -1, 470, 800],
        "close_exit_ns": [160, 210, -1, 470, 750],
        "hold_cash": [3., 100., np.nan, 12., 1.],
        "close_cash": [2., 100., np.nan, 12., -1.],
        "side": [1, -1, 1, 1, -1], "lag_min": [1., 2., 0., 0., 8.],
        "spread_r": [.1, .1, .3, .2, .5], "visit_ns": [145, 0, 0, 0, 720],
        "eligible": [True, False, False, False, True],
        "model_close": [True, False, False, False, False],
    })


def test_whole_queue_busy_unknown_and_day_reset():
    frame = inputs()
    dates = ["2026-09-01", "2026-09-02", "2026-09-03"]
    bank = accounts.Bank(frame, dates)
    ledger, days = bank.replay(frame.model_close.to_numpy())
    assert list(ledger.status) == ["known", "known", "unknown", "frozen", "known"]
    assert list(days.known_cash) == [102, 1, 0]
    assert list(days.complete) == [False, True, True]
    baseline, _ = bank.replay(np.zeros(len(frame), bool))
    assert list(baseline.status) == ["known", "displaced", "unknown", "frozen", "known"]
    assert ledger.close_request.sum() == 1
    assert ledger.eligible_reached.sum() == 2


def test_unknown_close_freezes_and_cannot_be_masked_by_known_hold():
    f = inputs()
    f.loc[0, ["close_cash","close_exit_ns"]] = [np.nan,-1]
    ledger, _ = accounts.Bank(f, sorted(f.date.unique())).replay(f.model_close.to_numpy())
    assert list(ledger.status) == ["unknown", "frozen", "frozen", "frozen", "known"]
    assert ledger.close_request.sum() == 1


def test_conditioned_assignments_enumerate_without_replacement():
    actions = np.array([True, False, True, False])
    eligible = np.ones(4, dtype=bool)
    strata = np.array([0, 0, 1, 1])
    draws, total, exact = accounts.assignments(actions, eligible, strata, 90, 100)
    out = {tuple(x) for x in draws}
    assert exact and total == len(out) == 4
    assert all(sum(x[:2]) == sum(x[2:]) == 1 for x in out)


def test_probabilities_use_past_only_and_pool_thin_strata():
    rates = pd.DataFrame({"side": [1, 1, -1], "early": [True, True, False],
                          "wide": [False, True, True], "n": [4, 8, 15], "closes": [4, 2, 3]})
    f = inputs()
    probs = accounts.past_probabilities(f, rates)
    assert probs[0] == .5
    assert probs[-1] == .2
    f.loc[0, ["close_cash", "hold_cash", "model_close"]] = [2000,-1000,False]
    assert np.array_equal(probs, accounts.past_probabilities(f, rates))


def test_policy_refuses_unreachable_or_backdated_decision():
    f = inputs()
    f.loc[0, "visit_ns"] = 99
    with pytest.raises(ValueError):
        accounts.Bank(f, sorted(f.date.unique()))


def test_full_report_keeps_missing_account_unknown_and_pins_matched_frequency(tmp_path):
    f = inputs()
    rates = pd.DataFrame({"side": [1,-1], "early": [True,False], "wide": [False,True],
                          "n": [12,15], "closes": [7,3]})
    accounts.report(f, ["2026-09-01","2026-09-02","2026-09-03"], rates, tmp_path, limit=10)
    actual = pd.read_csv(tmp_path/"accounts.csv").set_index("policy")
    assert actual.loc["model", "known_cash"] == 103.
    assert np.isnan(actual.loc["model", "whole_cash"])
    assert actual.loc["parent_tp", "known_cash"] == 101.3
    assert actual.loc["parent_tp", "eligible_reached"] == 0
    assert actual.loc["model", "paired_complete_days"] == 2
    assert actual.loc["model", "paired_delta"] == 0.
    draws = pd.read_parquet(tmp_path/"draws.parquet")
    count = draws[draws["mode"]=="matched_count"]
    assert set(count.close_requests) == {1}
    assert set(count.eligible_reached) == {2}
    assert len(count) == 2
    controls = pd.read_csv(tmp_path/"controls.csv").set_index("mode")
    assert controls.loc["matched_context","matched"] == 1


def test_zero_signal_dates_documented_and_test_suffix_cannot_change_old_random_flags(tmp_path):
    f = inputs()
    rates = pd.DataFrame({"side":[1],"early":[True],"wide":[False],"n":[20],"closes":[15]})
    for name,subset in [("empty",f.iloc[:0]),("prefix",f.iloc[:4]),("full",f)]:
        accounts.report(subset,["2026-09-01","2026-09-02"],rates,tmp_path/name,limit=3)
    empty=pd.read_csv(tmp_path/"empty"/"accounts.csv")
    assert (empty["whole_cash"]==0).all() and (empty["complete_dates"]==2).all()
    before=pd.read_parquet(tmp_path/"prefix"/"ledger.parquet").query("policy=='random_causal_seed0'")
    after=pd.read_parquet(tmp_path/"full"/"ledger.parquet").query("policy=='random_causal_seed0'")
    assert before.close_request.tolist()==after.close_request.iloc[:4].tolist()
