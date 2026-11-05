"""Independent path examples and invariances for episode-relative contracts.

The scalar oracle uses exact rational price coordinates and evaluates the
complete supported interval before assigning a first event. It deliberately
does not call the native scanner or its finite-outcome encoder.
"""
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from experiments.relative_episode_v1.organizer import organize
from experiments.relative_episode_v1.targets import target


NS = 1_000_000_000
BASE = 1_780_000_000 * NS


def nano(value):
    return int(Decimal(str(value)) * NS)


def tape(prices, seconds=None, *, valid=None, epochs=None):
    if seconds is None:
        seconds = list(range(len(prices)))
    mid = np.array([nano(p) for p in prices], dtype=np.int64)
    clocks = np.array([BASE + nano(s) for s in seconds], dtype=np.int64)
    return pd.DataFrame(dict(
        t_ns=clocks, available_ns=clocks, bid_nano=mid - 50_000_000,
        ask_nano=mid + 50_000_000,
        valid=np.ones(len(prices), bool) if valid is None else valid,
        epoch=np.zeros(len(prices), np.int64) if epochs is None else epochs,
    ))


def origin(price=108, extreme=110, anchor=100, side=1, second=0):
    return dict(t_ns=BASE + nano(second), price2=2 * nano(price),
                extreme2=2 * nano(extreme), anchor2=2 * nano(anchor), side=side)


def scalar_reference(quotes, state, horizon, coverage, max_gap_seconds=30):
    """Small exact-arithmetic audit oracle, also callable by artifact checks."""
    rows = quotes.to_dict("records")
    start_time = int(state["t_ns"])
    end_time = start_time + horizon * NS
    available = [i for i, row in enumerate(rows) if row["available_ns"] <= start_time]
    if not available:
        return dict(known=False)
    a = available[-1]
    path = rows[a:a + 1] + [row for row in rows[a + 1:] if row["available_ns"] <= end_time]
    amplitude = abs(int(state["extreme2"]) - int(state["anchor2"]))
    max_gap = nano(max_gap_seconds)
    side = state["side"]
    if amplitude == 0 or side not in (-1, 1):
        return dict(known=False)
    if end_time >= coverage or start_time - path[0]["available_ns"] > max_gap:
        return dict(known=False)
    if end_time - path[-1]["available_ns"] > max_gap:
        return dict(known=False)
    if any(not r["valid"] or r["epoch"] < 0 or r["bid_nano"] <= 0
           or r["ask_nano"] <= r["bid_nano"] or r["epoch"] != path[0]["epoch"] for r in path):
        return dict(known=False)
    if any(b["available_ns"] - a["available_ns"] > max_gap for a, b in zip(path, path[1:])):
        return dict(known=False)
    prices = [int(r["bid_nano"]) + int(r["ask_nano"]) for r in path]
    if prices[0] != state["price2"]:
        return dict(known=False)
    # Each rational coordinate addresses an immutable past anchor, never a
    # maximum/minimum learned from the future under evaluation.
    down = [Fraction(side * (int(state["price2"]) - p), amplitude) for p in prices]
    up = [Fraction(side * (p - int(state["extreme2"])), amplitude) for p in prices]
    crossings = [(i, "DEEP") for i in range(1, len(path)) if down[i] >= Fraction(1, 4)]
    crossings += [(i, "EXTEND") for i in range(1, len(path)) if up[i] >= Fraction(1, 4)]
    first = min(crossings) if crossings else None
    event = first[1] if first else "NONE"
    event_ns = int(path[first[0]]["available_ns"]) if first else -1
    return dict(known=True, event=event, event_ns=event_ns,
                depth=float(max([Fraction(0), *down])),
                extension=float(max([Fraction(0), *up])),
                terminal=float(Fraction(side * (prices[-1] - int(state["price2"])), amplitude)),
                event_seconds=(event_ns - start_time) / NS if first else float(horizon))


def check_reference(q, state, horizon=10, coverage=None, max_gap_seconds=30):
    if coverage is None:
        coverage = state["t_ns"] + horizon * NS + 1
    observed = target(q, state, horizon, coverage, max_gap_seconds)
    expected = scalar_reference(q, state, horizon, coverage, max_gap_seconds)
    assert observed["known"] == expected["known"]
    if expected["known"]:
        for key in ("event", "event_ns"):
            assert observed[key] == expected[key]
        for key in ("depth", "extension", "terminal", "event_seconds"):
            assert observed[key] == pytest.approx(expected[key], abs=1e-12)
    else:
        assert observed["event"] == "UNKNOWN"
        assert observed["state_index"] == -1
        assert np.isnan(observed["depth"])
    return observed


def test_depth_excludes_retracement_already_seen_before_forecast():
    # The visible 110 -> 108 belongs to X. Only the future 108 -> 106 is Y.
    result = check_reference(tape([108, 106, 108], [0, 5, 10]), origin())
    assert result["depth"] == pytest.approx(0.2)
    assert result["event"] == "NONE"
    assert result["depth"] != pytest.approx(0.4)


def test_extension_begins_beyond_frozen_extreme_not_current_price():
    result = check_reference(tape([108, 111, 109], [0, 5, 10]), origin())
    assert result["extension"] == pytest.approx(0.1)
    assert result["event"] == "NONE"


def test_equal_extrema_with_different_order_are_different_outcomes():
    first_down = check_reference(tape([108, 105, 113, 108], [0, 2, 6, 10]), origin())
    first_up = check_reference(tape([108, 113, 105, 108], [0, 2, 6, 10]), origin())
    assert first_down["depth"] == first_up["depth"] == pytest.approx(.3)
    assert first_down["extension"] == first_up["extension"] == pytest.approx(.3)
    assert first_down["terminal"] == first_up["terminal"] == 0
    assert first_down["event"] == "DEEP"
    assert first_up["event"] == "EXTEND"
    assert first_down["state_index"] != first_up["state_index"]


def test_first_event_does_not_end_scale_measurement_or_release_feedback():
    q = tape([108, 105.5, 100, 125], [0, 1, 8, 10])
    result = check_reference(q, origin())
    assert result["event"] == "DEEP"
    assert result["event_seconds"] == 1
    assert result["depth"] == pytest.approx(.8)
    assert result["extension"] == pytest.approx(1.5)
    assert result["release_ns"] == BASE + 10 * NS
    assert result["release_ns"] > result["event_ns"]


@pytest.mark.parametrize("defect", ["invalid", "epoch", "gap", "coverage", "stale_end"])
def test_supported_none_differs_from_unobserved_future(defect):
    q = tape([108, 108.1, 108], [0, 5, 10])
    state = origin()
    healthy = check_reference(q, state)
    assert healthy["known"] and healthy["event"] == "NONE"
    coverage = BASE + 10 * NS + 1
    max_gap = 30
    if defect == "invalid":
        q.loc[1, "valid"] = False
    elif defect == "epoch":
        q.loc[1:, "epoch"] = 1
    elif defect == "gap":
        max_gap = 4
    elif defect == "coverage":
        coverage = BASE + 10 * NS  # The source bound is exclusive.
    else:
        q = q.iloc[:1]
        max_gap = 9
    result = check_reference(q, state, coverage=coverage, max_gap_seconds=max_gap)
    assert not result["known"]


def test_invalid_quote_after_first_hit_censors_full_path_contract():
    q = tape([108, 105, 113, 110], [0, 1, 8, 10], valid=[True, True, False, True])
    assert not check_reference(q, origin())["known"]


@pytest.mark.parametrize("shift,factor,reflect", [(50, 1, False), (0, 3, False), (300, 1, True), (300, 2, True)])
def test_price_translation_positive_scaling_and_reflection(shift, factor, reflect):
    prices = [108, 105, 115, 110]
    original = check_reference(tape(prices, [0, 2, 7, 10]), origin())
    sign = -1 if reflect else 1
    transform = lambda p: shift + sign * factor * p
    changed = check_reference(
        tape([transform(p) for p in prices], [0, 2, 7, 10]),
        origin(transform(108), transform(110), transform(100), side=sign),
    )
    for key in ("event", "event_ns", "depth_bin", "extension_bin", "time_bin", "state_index"):
        assert changed[key] == original[key]
    for key in ("depth", "extension", "terminal", "event_seconds"):
        assert changed[key] == pytest.approx(original[key], abs=1e-12)


@pytest.mark.parametrize("fraction,bin_index", [("0.25", 1), ("0.75", 2), ("1.5", 3)])
@pytest.mark.parametrize("direction", ["DEEP", "EXTEND"])
def test_exact_scale_edges_enter_upper_bin(fraction, bin_index, direction):
    amount = Decimal(fraction) * Decimal(10)
    endpoint = Decimal(108) - amount if direction == "DEEP" else Decimal(110) + amount
    result = check_reference(tape([108, endpoint, 108], [0, 5, 10]), origin())
    assert result["event"] == direction
    assert result["depth_bin" if direction == "DEEP" else "extension_bin"] == bin_index


def test_one_nano_below_first_threshold_does_not_count_as_contact():
    almost = Decimal("105.500000001")
    result = check_reference(tape([108, almost, 108], [0, 5, 10]), origin())
    assert result["event"] == "NONE"
    assert result["depth_bin"] == 0


@pytest.mark.parametrize("event_second,expected_bin", [(1.999999999, 0), (2, 1), (6, 2), (10, 2)])
def test_event_time_edges_and_exact_deadline(event_second, expected_bin):
    q = tape([108, 105.5], [0, event_second])
    result = check_reference(q, origin())
    assert result["event"] == "DEEP"
    assert result["time_bin"] == expected_bin


def test_future_after_deadline_cannot_repair_or_change_target():
    q = tape([108, 108, 105], [0, 10, 11])
    first = check_reference(q, origin())
    changed = check_reference(q.iloc[:2], origin())
    assert first == changed


def test_scalar_oracle_on_deterministic_varied_paths():
    rng = np.random.default_rng(1805)
    for _ in range(40):
        # Quarter-dollar steps keep geometric edge cases exact in integer tape.
        prices = np.r_[108., 108. + np.cumsum(rng.integers(-12, 13, size=10)) / 4]
        check_reference(tape(prices), origin())


def bars(seconds, atr=2):
    return pd.DataFrame(dict(t_ns=np.array([BASE + nano(s) for s in seconds], dtype=np.int64),
                             atr14=np.full(len(seconds), atr, dtype=float)))


CFG = dict(min_reversal_usd=.5, counter_fraction=.15, max_quote_gap_seconds=30)


def test_organizer_publication_is_not_backdated_to_remembered_anchor():
    q = tape([100, 100, 101, 102], [0, 1, 2, 5])
    states = organize(q, bars([0, 3, 6]), 1., CFG)
    assert states.iloc[1].side == 0  # Unknown must not masquerade as a short leg.
    assert states.iloc[1].recognized_ns == -1
    known = states.iloc[2]
    assert known.side == 1
    assert known.anchor_ns == BASE + NS
    assert known.recognized_ns == BASE + 5 * NS
    assert known.recognized_ns > known.anchor_ns
    assert known.age_since_recognition == 1


def test_organizer_future_prefix_invariance():
    q = tape([100, 100, 104, 103, 110, 90], [0, 1, 10, 20, 30, 40])
    b = bars([0, 10, 20, 30, 40])
    full = organize(q, b, .75, CFG)
    cutoff = BASE + 20 * NS
    prefix = organize(q[q.available_ns <= cutoff], b[b.t_ns <= cutoff], .75, CFG)
    pd.testing.assert_frame_equal(full.iloc[:len(prefix)].reset_index(drop=True), prefix)
    # A radically different tail must likewise leave the frozen prefix alone.
    changed = q.copy()
    changed.loc[changed.available_ns > cutoff, ["bid_nano", "ask_nano"]] += 100 * NS
    pd.testing.assert_frame_equal(organize(changed, b, .75, CFG).iloc[:len(prefix)], prefix)


def test_organizer_gap_resets_identity_and_previous_leg_memory():
    q = tape([100, 100, 104, 104, 108], [0, 1, 10, 50, 55])
    result = organize(q, bars([0, 10, 50, 55]), 1., CFG)
    before, reset, after = result.iloc[1], result.iloc[2], result.iloc[3]
    assert before.side == 1
    assert reset.recognized_ns == -1
    assert after.side == 1
    assert after.anchor_ns == BASE + 50 * NS
    assert after.recognized_ns == BASE + 55 * NS
    assert after.episode_number > before.episode_number
    assert np.isnan(after.previous_amplitude)


def test_local_reversal_can_coexist_with_broad_pullback():
    q = tape([100, 100, 104, 102.5], [0, 1, 10, 20])
    b = bars([0, 10, 20])
    local = organize(q, b, .75, CFG).iloc[-1]
    broad = organize(q, b, 1.5, CFG).iloc[-1]
    assert local.side == -1
    assert broad.side == 1
    assert broad.phase_index == 1
    assert broad.known_depth == pytest.approx(1.5 / 4)
    assert local.recognized_ns == BASE + 20 * NS
    assert broad.recognized_ns == BASE + 10 * NS


def test_unrecognized_larger_scale_is_not_a_downward_leg():
    q = tape([100, 100, 102], [0, 1, 10])
    b = bars([0, 10])
    local = organize(q, b, .75, CFG).iloc[-1]
    broad = organize(q, b, 1.5, CFG).iloc[-1]
    assert local.side == 1
    assert broad.side == 0
    assert broad.recognized_ns == -1
    assert np.isnan(broad.amplitude)
