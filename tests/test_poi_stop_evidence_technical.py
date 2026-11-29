import numpy as np
import pytest

from experiments.poi_stop_evidence.technical import first_event, market_threshold


def test_full_quote_must_clear_barrier_and_earliest_touch_wins():
    t = np.array([10, 12, 14, 17, 18])
    bid = np.array([99.9, 100.4, 100.5, 99.2, 100.5])
    ask = np.array([100.1, 100.9, 100.8, 99.5, 100.7])
    for side, expected in [(1, "inside"), (-1, "outside")]:
        assert first_event(t, bid, ask, 10, 17, 18, side, .5) == (expected, 14)


def test_touch_after_horizon_does_not_enter_label():
    t = np.array([9, 13, 15])
    assert first_event(t, np.array([9., 9., 11.]), np.array([11., 11., 12.]),
                       10, 14, 15, 1, .5) == ("timeout", 14)


def test_missing_coverage_censors_only_unresolved_outcomes():
    t = np.array([9, 13, 20])
    bid = np.array([9.9, 10.6, 11.])
    ask = bid + .2
    assert first_event(t, bid, ask, 10, 25, 14, 1, .5) == ("inside", 13)
    assert first_event(t, bid, ask, 10, 25, 12, 1, .5) == ("unknown", 12)


@pytest.mark.parametrize("mid,wall", [(101., 100.), (99., 100.)])
def test_wall_threshold_extends_both_future_targets_past_current_mid_and_wall(mid, wall):
    h = market_threshold(mid, wall, 1., "wall")
    assert mid + h >= max(mid, wall) + .1 - 1e-9
    assert mid - h <= min(mid, wall) - .1 + 1e-9

