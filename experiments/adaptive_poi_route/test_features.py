import os
from pathlib import Path

import numpy as np
import pytest

from experiments.adaptive_poi_route.features import NS, QuoteContext


def tape(price_ticks, spread_ticks=None, seg=None):
    """One actual book publication per second; bids and asks in $0.10 ticks."""
    bids = np.asarray(price_ticks, dtype=np.int32)
    time = np.arange(len(bids), dtype=np.int64) * NS
    spread = np.full(len(bids), 2) if spread_ticks is None else np.asarray(spread_ticks)
    segment = np.ones(len(bids), dtype=np.int32) if seg is None else np.asarray(seg)
    return (time, time, bids, bids + spread, segment)


def context(arrays):
    return QuoteContext(*arrays, day_start_ns=0, london_open_ns=600 * NS)


@pytest.mark.parametrize("step", [-1, 0, 1])
def test_displacement_uses_one_subtraction_and_preserves_its_sign(step):
    bids = 40_000 + step * (np.arange(1801) // 60)
    ctx = context(tape(bids))
    row = ctx.at(1500 * NS, 1)
    assert row["x_utc_change_usd"] == pytest.approx(2.5 * step)
    assert row["x_london_change_usd"] == pytest.approx(1.5 * step)
    assert row["x_utc_range_usd"] == pytest.approx(2.5 * abs(step))
    assert row["x_london_range_usd"] == pytest.approx(1.5 * abs(step))
    assert row["x_atr20_usd"] == pytest.approx(.1 * abs(step))
    if step:
        assert row["x_utc_change_atr"] == pytest.approx(25 * step)
        assert row["x_london_change_atr"] == pytest.approx(15 * step)
    else:
        assert np.isnan(row["x_utc_change_atr"])


def test_prefix_matches_when_future_is_removed_or_changed():
    bids = 40_000 + np.round(36 * np.sin(np.arange(1900) / 25)).astype(int)
    data = tape(bids, 2 + (np.arange(1900) % 3))
    decision = 1500 * NS + NS // 2
    full = context(data).at(decision, -1, 3999.5, 900 * NS)
    earlier = context(tuple(a[:1501] for a in data)).at(decision, -1, 3999.5, 900 * NS)
    bids[1501:] += 1000
    mutated = context(tape(bids, 2 + (np.arange(1900) % 3))).at(decision, -1, 3999.5, 900 * NS)
    assert np.isfinite(full["x_renko2_age_s"])
    assert np.isfinite(full["x_atr20_usd"])
    for key in full:
        np.testing.assert_allclose([earlier[key], mutated[key]], full[key], equal_nan=True)


def test_reset_censors_day_and_past_window_then_window_recovers():
    bids = np.arange(1801) // 60 + 40_000
    segments = np.where(np.arange(1801) < 810, 1, 2)
    ctx = context(tape(bids, seg=segments))
    reset = ctx.at(820 * NS, 1)
    assert not reset["x_utc_complete"] and not reset["x_london_complete"]
    assert np.isnan(reset["x_london_change_usd"])
    assert np.isnan(reset["x_efficiency5"])
    assert np.isnan(reset["x_atr20_usd"])
    assert np.isfinite(ctx.at(1500 * NS, 1)["x_efficiency5"])


def test_clock_aligned_spread_churn_poi_publication_and_stale_quotes():
    bids = 40_000 + np.arange(1801) // 60
    spreads = np.full(len(bids), 2)
    spreads[1500:] = 4
    ctx = context(tape(bids, spreads))
    row = ctx.at(1500 * NS, -1, 4001., 1470 * NS)
    assert row["x_spread_usd"] == pytest.approx(.4)
    assert row["x_spread_churn_s"] == pytest.approx(1/300)
    assert row["x_poi_age_min"] == pytest.approx(.5)
    assert row["x_poi_distance_atr"] == pytest.approx(17.)
    assert np.isnan(ctx.at(1500 * NS, -1, 4001., 1501 * NS)["x_poi_age_min"])
    assert np.isnan(ctx.at(1816 * NS, 1)["x_spread_usd"])


def test_renko_counts_only_confirmed_bodies_and_dates_the_two_brick_reversal():
    bids = np.full(610, 40_000)
    bids[603:605] += 40  # A single $4 midpoint move prints two $2 bodies.
    bids[605:607] += 20  # $2 back does not confirm a reversal.
    ctx = context(tape(bids))
    before = ctx.at(602 * NS, 1)
    assert before["x_renko2_bodies_5m"] == 0
    assert np.isnan(before["x_renko2_side"])
    waiting = ctx.at(606 * NS, 1)
    assert waiting["x_renko2_bodies_5m"] == 2.
    assert waiting["x_renko2_net_5m"] == 2.
    assert waiting["x_renko2_age_s"] == 3.
    reversal = ctx.at(607 * NS, 1)
    assert reversal["x_renko2_side"] == -1.
    assert reversal["x_renko2_bodies_5m"] == 3.
    assert reversal["x_renko2_net_5m"] == 1.
    assert reversal["x_renko2_age_s"] == 0.


def test_unsupported_open_and_side_contract():
    bids = np.full(700, 40_000)
    segments = np.where(np.arange(700) < 16, -1, 1)
    ctx = context(tape(bids, seg=segments))
    assert np.isnan(ctx.at(300 * NS, -1)["x_utc_change_usd"])
    assert np.isnan(ctx.at(300 * NS, -1)["x_london_change_usd"])
    assert ctx.at(650 * NS, -1)["x_london_complete"] == 1.
    with pytest.raises(ValueError, match="side"):
        ctx.at(650 * NS, 0)


@pytest.mark.skipif(os.environ.get("GC_NATIVE_FEATURE_AUDIT") != "1",
                    reason="Set GC_NATIVE_FEATURE_AUDIT=1 with the local GC archive mounted")
def test_native_four_weeks_against_independent_bars_and_truncated_tapes():
    """Check every accepted edge from the frozen four-week sample, and one prefix per week."""
    import pandas as pd

    from experiments.adaptive_poi_route.features import MINUTE
    from experiments.brick_risk_player.build import tape as native_tape

    root = Path(__file__).resolve().parents[2] / "research_results/four_week_trader_review_20261128"
    attempts = pd.read_csv(root / "day_attempts.csv")
    days = pd.read_csv(root / "day_scenarios.csv").set_index("day")
    accepted = attempts[attempts.accepted_ns > 0]
    assert len(accepted) == 72 and accepted.day.nunique() == 16
    checked_weeks = set()
    for day, events in accepted.groupby("day"):
        raw, t, bid, ask, seg = native_tape(day)
        mid = (bid.astype(np.int64) + ask) / 20
        utc = pd.Timestamp(day, tz="UTC").value
        london = int(days.at[day, "pub_ns"])
        ctx = QuoteContext(raw, t, bid, ask, seg, day_start_ns=utc, london_open_ns=london)
        utc_first = np.flatnonzero((t >= utc) & (t <= utc + 15 * NS) & (seg >= 0))[0]
        london_first = t.searchsorted(london, side="right") - 1
        for event in events.itertuples():
            now = int(event.accepted_ns)
            after = t.searchsorted(now, side="right")
            args = (now, int(event.side), float(event.edge), london)
            row = ctx.at(*args)
            assert row["x_utc_change_usd"] == mid[after-1] - mid[utc_first]
            assert row["x_london_change_usd"] == mid[after-1] - mid[london_first]
            stop = now // MINUTE * MINUTE
            start = stop - 20 * MINUTE
            inside = (t >= start) & (t < stop)
            bars = pd.Series(mid[inside], index=pd.to_datetime(t[inside])).resample("1min").ohlc()
            previous = bars.close.shift(1)
            previous.iloc[0] = mid[t.searchsorted(start)-1]
            true_ranges = pd.concat([bars.high - bars.low, (bars.high - previous).abs(),
                                     (bars.low - previous).abs()], axis=1).max(axis=1)
            assert len(true_ranges) == 20
            assert row["x_atr20_usd"] == pytest.approx(true_ranges.mean(), rel=1e-12)
            if event.week in checked_weeks:
                continue
            subset = (raw[:raw.searchsorted(now, side="right")], t[:after], bid[:after],
                      ask[:after], seg[:after])
            prefix = QuoteContext(*subset, day_start_ns=utc, london_open_ns=london).at(*args)
            np.testing.assert_allclose(list(prefix.values()), list(row.values()),
                                       rtol=0, atol=0, equal_nan=True)
            checked_weeks.add(event.week)
    assert len(checked_weeks) == 4
