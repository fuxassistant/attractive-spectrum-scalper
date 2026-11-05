"""Independent small-path checks for fixed opening potential contracts."""
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from experiments.opening_potential_v1.targets import (
    ACTIONS, NS, evaluate_origin, frozen_risk_nano, quote_arrays,
)

BASE = 1_780_000_000 * NS


def nano(value):
    return int(Decimal(str(value)) * NS)


def tape(events=None, *, seconds=None, spread=.2):
    """Carry specified changes over a tiny fully supported publication tape."""
    if seconds is None:
        seconds = np.arange(302)
    events = {0: 100., **(events or {})}
    keys = sorted(events)
    bids = [nano(events[max(k for k in keys if k <= s)]) for s in seconds]
    t = np.array([BASE + nano(s) for s in seconds], dtype=np.int64)
    return pd.DataFrame(dict(available_ns=t, t_ns=t, bid_nano=np.array(bids, np.int64),
                             ask_nano=np.array(bids, np.int64) + nano(spread),
                             valid=True, epoch=np.zeros(len(t), np.int64)))


def state(*, side=1, amplitude=2., t_ns=BASE):
    return dict(origin_id="tiny", t_ns=t_ns, side=side, amplitude=amplitude)


def run(q, origin=None, coverage=None):
    if coverage is None:
        coverage = int(q.available_ns.iloc[-1]) + 1
    return evaluate_origin(quote_arrays(q), state() if origin is None else origin, coverage)


def clean_reference(q, origin):
    """Independent exact-rational scalar oracle for supported clean paths."""
    now = int(origin["t_ns"])
    end = now + 300 * NS
    rows = q.to_dict("records")
    initial = [r for r in rows if r["available_ns"] <= now][-1]
    future = [r for r in rows if now < r["available_ns"] <= end]
    r = Fraction(max(Decimal("1"), Decimal(str(origin["amplitude"])) / 2))
    r = Fraction(-(-r // Fraction(1, 10)), 10)
    out = []
    for side in [origin["side"], -origin["side"]]:
        path = [(now, Fraction(0))] + [
            (int(row["available_ns"]), Fraction(side * (row["bid_nano"] - initial["bid_nano"]), NS) / r)
            for row in future]
        under = sum(b[0] - a[0] for a, b in zip(path, path[1:]) if a[1] < 0)
        under += end - path[-1][0] if path[-1][1] < 0 else 0
        for take in (1, 2):
            hit = next(((t, value, "TAKE" if value >= take else "STOP")
                        for t, value in path[1:] if t < end and (value >= take or value <= -1)), None)
            event = hit[2] if hit else "TIMEOUT"
            exit_ns = hit[0] if hit else end
            value = hit[1] if hit else path[-1][1]
            seconds = Fraction(exit_ns - now, NS)
            bin_id = int(seconds > 60) + int(seconds > 180)
            index = bin_id if event == "TAKE" else (3 + bin_id if event == "STOP" else 6)
            out.append(dict(clean_event=event, clean_exit_ns=exit_ns,
                            clean_reward_R=float(value), clean_state_index=index,
                            terminal_R=float(path[-1][1]), mfe_R=float(max(v for _, v in path)),
                            mae_R=float(min(v for _, v in path)),
                            time_underwater_fraction=float(Fraction(under, 300 * NS))))
    return out


def test_tick_rounding_uses_upward_decimal_convention():
    for amplitude, risk in [(1., 1.), (2., 1.), (2.2, 1.1), (2.21, 1.2), (3.6, 1.8)]:
        assert frozen_risk_nano(amplitude) == nano(risk)
    for amplitude in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            frozen_risk_nano(amplitude)


def test_shared_path_keeps_overshoot_and_continues_after_early_exit():
    q = tape({10: 101.3, 20: 103., 30: 98., 280: 100.7})
    r = run(q)
    assert [x["action_id"] for x in r] == list(ACTIONS)
    assert r[0]["clean_event"] == "TAKE"
    assert r[0]["clean_reward_R"] == pytest.approx(1.3)
    assert r[1]["clean_reward_R"] == pytest.approx(3.)
    assert r[0]["mfe_R"] == r[1]["mfe_R"] == 3.
    assert r[0]["mae_R"] == r[1]["mae_R"] == -2.
    assert r[0]["terminal_R"] == pytest.approx(.7)
    assert r[0]["return_through_zero_after_gain1"] == 1.
    assert r[0]["retention_after_gain1"] == 1.
    assert r[0]["release_ns"] == BASE + 300 * NS
    assert r[0]["clean_exit_ns"] < r[0]["release_ns"]


def test_identical_extrema_different_order_change_action_consequence():
    up = run(tape({10: 102., 20: 98., 290: 100.}))
    down = run(tape({10: 98., 20: 102., 290: 100.}))
    assert up[0]["mfe_R"] == down[0]["mfe_R"] == 2
    assert up[0]["mae_R"] == down[0]["mae_R"] == -2
    assert up[0]["clean_event"] == "TAKE"
    assert down[0]["clean_event"] == "STOP"


@pytest.mark.parametrize("second,bin_id", [(60, 0), (61, 1), (180, 1), (181, 2), (299, 2)])
def test_first_passage_time_bins_including_equal_boundaries(second, bin_id):
    r = run(tape({second: 101.}))
    assert r[0]["clean_state_index"] == bin_id
    assert r[2]["clean_state_index"] == 3 + bin_id


def test_timeout_wins_exact_deadline_tie_but_shadow_includes_quote():
    r = run(tape({300: 102.5}))
    assert r[0]["clean_event"] == "TIMEOUT"
    assert r[0]["clean_state_index"] == 6
    assert r[0]["clean_reward_R"] == 2.5
    assert r[0]["first_gain_2_seconds"] == 300
    assert r[0]["economic_reason"] == "TIMEOUT"
    assert r[0]["economic_exit_ns"] == BASE + 301 * NS
    assert r[0]["economic_release_ns"] > r[0]["release_ns"]


def test_underwater_is_time_weighted_and_retention_has_applicability():
    seconds = [0, 1, 1.01, 1.02, *range(2, 302)]
    r = run(tape({1: 99.8, 2: 100.}, seconds=seconds))
    assert r[0]["time_underwater_fraction"] == pytest.approx(1 / 300)
    assert r[2]["time_underwater_fraction"] == 0
    assert np.isnan(r[0]["retention_after_gain1"])
    assert np.isnan(r[0]["return_through_zero_after_gain1"])
    assert r[0]["gain1_reached"] == 0.
    assert np.isnan(r[0]["first_gain_1_seconds"])


def test_same_bid_mirror_and_relative_action_direction():
    original = tape({10: 101.2, 70: 99.4, 200: 100.8})
    reflected = original.copy()
    reflected["bid_nano"] = 2 * nano(100) - original.bid_nano
    reflected["ask_nano"] = reflected.bid_nano + nano(.2)
    a = run(original, state(side=1))
    b = run(reflected, state(side=-1))
    for left, right in zip(a, b):
        assert left["physical_side"] == -right["physical_side"]
        for key in ("clean_reward_R", "terminal_R", "mfe_R", "mae_R", "time_underwater_fraction",
                    "clean_state_index", "clean_exit_ns"):
            assert left[key] == pytest.approx(right[key])
        assert left["economic_reward_R"] == pytest.approx(right["economic_reward_R"])


@pytest.mark.parametrize("defect", ["invalid", "epoch", "gap", "coverage", "stale_end"])
def test_full_horizon_unknown_preserves_known_early_action(defect):
    q = tape({10: 102., 11: 102.})
    coverage = int(q.available_ns.iloc[-1]) + 1
    if defect == "invalid":
        q.loc[100, "valid"] = False
    elif defect == "epoch":
        q.loc[100:, "epoch"] = 1
    elif defect == "gap":
        q = q.drop(index=range(100, 132))
    elif defect == "coverage":
        q = q[q.available_ns < BASE + 300 * NS]
        coverage = BASE + 300 * NS
    else:
        q = q.iloc[:200]
    r = run(q, coverage=coverage)
    assert not r[0]["full_horizon_known"]
    assert r[0]["clean_event"] == "UNKNOWN"
    assert r[0]["clean_state_index"] == -1
    assert np.isnan(r[0]["mfe_R"])
    assert r[0]["clean_status"] == "COMPLETE"
    assert r[0]["clean_action_event"] == "TAKE"
    assert r[0]["clean_reward_R"] == 2
    assert r[0]["economic_status"] == "COMPLETE"


def test_unsupported_origin_never_becomes_zero_reward():
    q = tape()
    q.loc[0, "valid"] = False
    r = run(q)
    assert all(x["clean_status"] == x["economic_status"] == "INELIGIBLE" for x in r)
    assert all(np.isnan(x["clean_reward_R"]) and np.isnan(x["economic_reward_R"]) for x in r)


def test_economic_latency_spread_fee_and_actual_overshoot():
    # Clean +1R hits at t=10; economic long needs +1.2 bid movement because
    # its ask entry is 100.2. Exit at t=12 includes later overshoot to 102.
    r = run(tape({10: 101., 11: 101.2, 12: 102.}))
    assert r[0]["clean_reward_R"] == 1
    assert r[0]["economic_entry_ns"] == BASE + NS
    assert r[0]["economic_trigger_ns"] == BASE + 11 * NS
    assert r[0]["economic_exit_ns"] == BASE + 12 * NS
    assert r[0]["economic_reward_usd_oz"] == pytest.approx(1.5)
    # The opposite position triggers -1R when ask=101.2, closes at ask101.4.
    assert r[2]["economic_trigger_ns"] == BASE + 10 * NS
    assert r[2]["economic_reward_usd_oz"] == pytest.approx(-1.7)


def test_publication_exactly_at_latency_deadline_does_not_fill():
    seconds = [0, .1, .100000001, .2, .200000001, *range(1, 302)]
    r = run(tape(seconds=seconds))
    assert r[0]["economic_entry_ns"] == BASE + 100_000_001


def test_economic_exit_support_loss_is_censored_even_with_known_clean_exit():
    q = tape({10: 101.5})
    q.loc[11, "valid"] = False
    r = run(q)
    assert r[0]["clean_status"] == "COMPLETE"
    assert r[0]["economic_status"] == "CENSORED"
    assert r[0]["economic_reason"] == "SUPPORT"
    assert np.isnan(r[0]["economic_reward_R"])


def test_empty_fill_is_separate_from_unknown_position():
    q = tape(seconds=[0, *range(3, 302)])
    r = run(q)
    assert r[0]["full_horizon_known"]
    assert r[0]["economic_status"] == "EMPTY"
    assert r[0]["economic_reward_R"] == 0
    assert r[0]["economic_entry_ns"] == -1


def test_prefix_future_poison_after_all_labels_mature_has_no_effect():
    q = tape({30: 101.5, 100: 99.})
    a = run(q)
    extra = tape({0: 120.}, seconds=[302, 303])
    b = run(pd.concat([q, extra], ignore_index=True))
    for left, right in zip(a, b):
        assert left.keys() == right.keys()
        for key in left:
            if isinstance(left[key], float) and np.isnan(left[key]):
                assert np.isnan(right[key])
            else:
                assert left[key] == right[key]


def test_independent_fraction_reference_on_small_random_paths():
    rng = np.random.default_rng(912)
    for _ in range(12):
        changes = rng.integers(-3, 4, 30).cumsum() / 10
        events = {10 * (i + 1): 100 + v for i, v in enumerate(changes)}
        q = tape(events)
        origin = state(side=int(rng.choice([-1, 1])), amplitude=float(rng.choice([2., 2.2, 2.21, 3.6])))
        observed = run(q, origin)
        expected = clean_reference(q, origin)
        for left, right in zip(observed, expected):
            for key, value in right.items():
                if isinstance(value, float):
                    assert left[key] == pytest.approx(value, abs=1e-12)
                else:
                    assert left[key] == value


def test_exact_integer_clocks_and_publication_support_required():
    q = tape()
    broken = q.copy()
    broken["available_ns"] = broken.available_ns.astype(float)
    with pytest.raises(TypeError):
        quote_arrays(broken)
    with pytest.raises(TypeError):
        run(q, state(t_ns=float(BASE)))
    broken = q.copy()
    broken.loc[1, "t_ns"] += NS
    with pytest.raises(ValueError):
        quote_arrays(broken)


def test_origin_outside_source_coverage_is_ineligible():
    q = tape(seconds=[0, 1])
    r = run(q, state(t_ns=BASE + 2 * NS), coverage=BASE + NS + 1)
    assert all(x["clean_status"] == x["economic_status"] == "INELIGIBLE" for x in r)
