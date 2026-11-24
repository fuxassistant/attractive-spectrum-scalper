import numpy as np
import pytest

from experiments.amplitude_oracle_v1.kernel import (
    RESULT_COLUMNS, run_plans, validate_tape,
)


def replay(times, mids, plans, *, spread=0.0, **options):
    times = np.rint(np.asarray(times) * 1e9).astype(np.int64)
    mids = np.asarray(mids, dtype=np.float64)
    bid, ask = mids - spread / 2, mids + spread / 2
    validate_tape(times, bid, ask)
    result = run_plans(times, bid, ask, 0, np.atleast_2d(plans), **options)
    return [dict(zip(RESULT_COLUMNS, row)) for row in result]


def plan(confirmation=0, horizon=9, grace=0, extra=0):
    return [1, 100, confirmation, 104, 98, horizon, grace, extra]


def test_market_orders_latency_spread_fee_and_both_directions():
    times = [0, 1, 1.05, 1.1, 1.2, 1.8, 1.9, 2]
    mids = [101, 100, 99, 99.5, 100, 104.5, 103.5, 101]
    long, = replay(times, mids, plan(), spread=.5)
    short_plan = [-1, 100, 0, 96, 102, 9, 0, 0]
    short, = replay(times, 200 - np.array(mids), short_plan, spread=.5)
    assert long["status"] == short["status"] == 1
    assert long["reason"] == short["reason"] == 3
    assert (long["entry_price"], long["exit_price"]) == (99.75, 103.25)
    assert (long["entry_offset_ns"], long["exit_offset_ns"]) == (1.1e9, 1.9e9)
    for name, expected in {"net": 3.2, "mae": .5, "mfe": 4.5, "giveback": 1.0}.items():
        assert long[name] == pytest.approx(expected)
        assert short[name] == pytest.approx(expected)


def test_duplicate_timestamp_and_no_retrospective_touch():
    # The first quote at t=1 disappears in the final publication group. The
    # origin at the zone cannot trigger an entry until an actual new visit.
    times = [0, 1, 1, 2, 3, 4, 5]
    mids = [100, 98, 101, 102, 100, 104, 105]
    trade, = replay(times, mids, plan())
    assert trade["entry_offset_ns"] == pytest.approx(3.1e9)
    assert trade["reason"] == 3


def test_timeout_exactly_nine_minutes_and_prefix_invariance():
    times = [0, 1, 1.1] + list(range(2, 546))
    mids = [101, 100, 100] + [101] * (len(times) - 3)
    actual, = replay(times, mids, plan(horizon=540), max_gap_s=10)
    mids[-1] = 70
    changed, = replay(times, mids, plan(horizon=540), max_gap_s=10)
    assert actual == changed
    assert actual["hold_s"] == pytest.approx(540)
    assert actual["exit_offset_ns"] == pytest.approx(541.1e9)
    assert actual["reason"] == 7
    with pytest.raises(ValueError):
        replay(times, mids, plan(horizon=541))


def test_grace_expires_without_new_tick_but_resets_on_recovery():
    times = [0, 1, 2, 3, 4, 6, 7]
    mids = [101, 100, 98, 99, 97.5, 99, 99]
    soft, hard = replay(times, mids, [plan(grace=1.2, extra=2), plan()])
    assert soft["reason"] == 5
    assert soft["exit_offset_ns"] == pytest.approx(5.3e9)
    assert soft["mae"] == pytest.approx(2.5)
    assert hard["exit_offset_ns"] == pytest.approx(2.1e9)
    assert hard["reason"] == 4


def test_guard_overshoot_and_further_loss_during_latency():
    times = [0, 1, 2, 2.2, 2.25, 2.3, 3]
    mids = [101, 100, 98, 96.5, 94.75, 95, 102]
    soft, = replay(times, mids, plan(grace=5, extra=1))
    assert soft["reason"] == 6
    assert soft["mae"] == pytest.approx(5.25)
    assert soft["net"] == pytest.approx(-5.3)


def test_overshot_inflight_entry_fills_and_takes_loss():
    times = [0, 1, 1.1, 1.2, 2]
    mids = [101, 100, 96, 94, 104]
    trade, = replay(times, mids, plan())
    assert (trade["entry_price"], trade["exit_price"]) == (96, 94)
    assert trade["net"] == pytest.approx(-2.3)
    assert trade["reason"] == 4


def test_no_touch_no_confirm_ttl_and_unsupported_exposure():
    no_touch, = replay([0, 1, 2], [101, 102, 102], plan(), entry_ttl_s=1)
    no_confirm, = replay([0, 1, 2], [101, 100, 99], plan(confirmation=1), entry_ttl_s=2)
    late, = replay([0, 1, 2], [101, 100, 99], plan(), entry_ttl_s=1.05)
    assert [(r["status"], r["reason"]) for r in (no_touch, no_confirm, late)] == [(0, 0), (0, 1), (3, 2)]
    assert all(np.isnan(r["net"]) for r in (no_touch, no_confirm, late))
    unsupported, = replay([0, 1, 2, 20], [101, 100, 99, 104], plan(), max_gap_s=3)
    assert unsupported["status"] == 2 and unsupported["reason"] == 8
    assert unsupported["entry_delay_s"] == pytest.approx(1.1)
    assert np.isnan(unsupported["net"]) and np.isnan(unsupported["mae"])
    ended, = replay([0, 1, 2], [101, 100, 99], plan())
    assert ended["status"] == 2 and ended["reason"] == 9
    broken, = replay([0, 1, 2, 3], [101, np.nan, 100, 104], plan())
    assert broken["status"] == 2 and broken["reason"] == 10


def test_touch_and_confirm_distinct_fills_and_known_timeout_tie():
    touch, confirm = replay(
        [0, 1, 1.3, 2, 2.9, 3], [101, 100, 99, 101, 104, 103],
        [plan(horizon=1.9), plan(confirmation=1, horizon=.9)],
        entry_ttl_s=2.1,
    )
    assert touch["entry_offset_ns"] == pytest.approx(1.1e9)
    assert confirm["entry_offset_ns"] == pytest.approx(2.1e9)
    assert touch["exit_offset_ns"] == confirm["exit_offset_ns"] == 3e9
    assert touch["reason"] == confirm["reason"] == 7
    assert touch["net"] > confirm["net"]
