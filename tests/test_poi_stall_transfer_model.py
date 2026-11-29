import numpy as np
import pandas as pd
import pytest

from experiments.poi_stall_transfer import model


def quotes(n=500):
    return pd.DataFrame({"t": np.arange(n, dtype=np.int64)*10**9, "bid": 9.9,
                         "ask": 10.1, "seg": 2})


def observe(q, tp_sec=310):
    return model.first_stall(q, tp_ns=int(tp_sec*10**9), side=1, target_zone=10., risk=.75)


def test_first_stall_is_invariant_to_every_quote_after_decision():
    q = quotes()
    when, x = observe(q)
    assert when == 328 * 10**9
    q.loc[q.t > when, ["bid", "ask"]] = [30., 31.]
    assert observe(q) == observe(q[q.t<=when]) == (when, x)
    assert observe(q[q.t<when]) is None
    assert x["active_at_origin"] == 0
    assert x["age_sec"] == 0.


def test_already_active_stall_decides_at_native_tp_using_left_grid():
    when,x = observe(quotes(), 350.5)
    assert when == 350_500_000_000
    assert x["active_at_origin"] == 1
    assert x["age_sec"] == pytest.approx(22.5)
    assert x["lag_min"] == 0.
    assert x["x_spread"] == pytest.approx(.2)


@pytest.mark.parametrize("change", ["segment", "missing_second"])
def test_gap_before_decision_stops_monitoring(change):
    q = quotes()
    if change == "segment":
        q.loc[325:, "seg"] = 3
    else:
        q = q.drop(index=325)
    assert observe(q) is None


def test_future_or_missing_keys_refused_before_inference():
    _,x = observe(quotes())
    with pytest.raises(ValueError, match="schema"):
        model.score_close(None, dict(x, release="BACK"))
    del x["age_sec"]
    with pytest.raises(ValueError, match="schema"):
        model.score_close(None, x)


def test_fit_eligibility_requires_both_fills_to_have_matured():
    d = pd.DataFrame(dict(visit_ns=[5]*5, decision_fill_ns=[6,6,6,-1,6],
                          cap_exec_ns=[9,10,11,9,9], close_inc=[1.,1.,1.,1.,np.nan],
                          hold_inc=[0.]*5, risk=[1.]*5, protected_live=[True]*5))
    assert model.training_mask(d, 10).tolist() == [True, False, False, False, False]
