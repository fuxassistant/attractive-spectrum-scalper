import numpy as np
import pandas as pd
from types import SimpleNamespace

from .eta import ResolutionClock, km_median, geometry_units, retain_position
from .clock_study import measure
from .replay import evaluate_arm
from experiments.landmark_level_routes.paths import NS


def test_right_censoring_does_not_turn_close_into_touch():
    assert km_median([1, 10, 20], [False, False, True]) == 20
    assert np.isinf(km_median([1, 2, 3], [True, False, False]))
    assert km_median([2, 2], [True, False]) == 2


def test_geometry_is_mirrored_and_scales_with_market():
    assert geometry_units(1, 100, 108, 98, 2) == geometry_units(-1, 100, 92, 102, 2) == 2
    assert np.isnan(geometry_units(1, 100, 98, 96, 2))
    assert np.isnan(geometry_units(1, 100, 104, 98, 0))


def test_thin_local_group_falls_back_and_unidentified_median_keeps_clock():
    history = pd.DataFrame({"day":["2026-01-05"]*6, "units":[1,2,3,4,5,6],
                           "elapsed_s":[2,3,5,8,10,12], "event":[True]*6})
    clock = ResolutionClock.fit(history)
    assert clock.estimate(2)[0] == 5 and clock.estimate(2)[1] == "global"
    assert np.isinf(ResolutionClock.fit(history.assign(event=False)).estimate(2)[0])


def test_reassessment_uses_liquidation_side_for_open_long_and_short():
    assert not retain_position(1, 105.1, 104.0, 105.0, 105.4)
    assert retain_position(-1, 105., 106., 104.4, 104.8)
    assert not retain_position(-1, 105., 104.5, 104.4, 104.8)


def test_review_action_cannot_depend_on_quote_after_review():
    times = np.array([0, .1, 1, 1.05, 1.1, 2, 2.1]) * NS
    times = times.astype("int64")
    bid = np.array([1000, 1000, 1004, 1004, 1004, 1006, 1006])
    ask = bid + 1
    proposal = SimpleNamespace(signal_ns=0, next_clock_ns=2*NS, side=1,
                               edge=99., guard_distance=1., poi_target=103.)
    for segments, settlement in (([1]*7, "TIME"), ([1, 1, 1, -1, -1, 2, 2], "GAP")):
        data = times, times, bid, ask, np.array(segments)
        base = evaluate_arm(data, 0, 1, 2*NS, target=103., stop=98.)
        out, _, action = measure(data, proposal, base, 1., True)
        assert action == "keep" and out["status"] == settlement


def test_barrier_coincident_with_review_wins_even_if_later_fill_is_unknown():
    times = (np.array([0, .1, 1, 1.05, 1.1, 2]) * NS).astype("int64")
    bid = np.array([1000, 1000, 1030, 1030, 1030, 1030])
    data = times, times, bid, bid+1, np.array([1, 1, 1, -1, 2, 2])
    proposal = SimpleNamespace(signal_ns=0, next_clock_ns=2*NS, side=1,
                               edge=99., guard_distance=1., poi_target=103.)
    base = evaluate_arm(data, 0, 1, 2*NS, target=103., stop=98.)
    out, _, action = measure(data, proposal, base, 1., True)
    assert out["status"] == "GAP" and out["trigger_ns"] == NS
    assert action == "before_review"
