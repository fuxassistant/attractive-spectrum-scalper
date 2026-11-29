"""Semantic future tests, distinct from causal retest admission in the ledger."""
import json

import numpy as np
import pandas as pd
import pytest

from experiments.poi_interaction_v1.targets import (
    DEFAULT_CONFIG, NS, TICK, TargetConfig, evaluate_retest, quote_arrays,
)


LOW = 100 * NS
HIGH = 101 * NS


def tape(times, bids, *, nanoseconds=False, valid=None, epoch=None):
    clocks = np.asarray(times, dtype=np.int64) * (1 if nanoseconds else NS)
    prices = np.rint(np.asarray(bids) * NS).astype(np.int64)
    return pd.DataFrame(dict(available_ns=clocks, bid_nano=prices,
                             ask_nano=prices + TICK,
                             valid=np.ones(len(prices), dtype=bool) if valid is None else np.asarray(valid, dtype=bool),
                             epoch=np.ones(len(prices), dtype=np.int64) if epoch is None else np.asarray(epoch, dtype=np.int64),
                             source_ordinal=np.arange(len(prices), dtype=np.int64)))


def complete(q, end=300):
    """Keep the last native quote supported; no artificial interpolated path."""
    rows = []
    last = q.iloc[-1]
    start = int(last.available_ns)
    for at in range(start + 10 * NS, end * NS + 1, 10 * NS):
        rows.append({**last.to_dict(), "available_ns": at,
                     "source_ordinal": len(q) + len(rows)})
    if rows:
        q = pd.concat([q, pd.DataFrame(rows)], ignore_index=True)
    return q.astype({"available_ns": "int64", "bid_nano": "int64", "ask_nano": "int64",
                     "source_ordinal": "int64", "epoch": "int64", "valid": "bool"})


def evaluate(q, *, side=-1, coverage=300 * NS, origin=0, config=None):
    return evaluate_retest(q, origin, LOW, HIGH, side, coverage, config)


@pytest.mark.parametrize("side,price,event", [(-1, 99., "REJECT"), (-1, 102., "PASS"),
                                               (1, 102., "REJECT"), (1, 99., "PASS")])
def test_side_is_place_of_approach_and_confirmation_is_new_future(side, price, event):
    result = evaluate(complete(tape([0, 1], [100.5, price])), side=side)
    assert result["first_training_label"] == event
    assert result["observed_first"]["onset_ns"] == NS
    assert result["observed_first"]["confirm_ns"] == 4 * NS
    assert result["full_horizon_known"]
    assert result["maturity_ns"] == 300 * NS


def test_acceptance_then_rejection_preserves_first_and_shadow_sequence():
    result = evaluate(complete(tape([0, 5, 11, 15], [100.5, 100.6, 98.9, 98.9])))
    assert result["first_training_label"] == "ACCEPT_IN"
    assert result["observed_first"]["confirm_ns"] == 10 * NS
    assert [(x["event"], x["confirm_ns"]) for x in result["shadow_transitions"]] == [
        ("ACCEPT_IN", 10 * NS), ("REJECT", 14 * NS)]
    assert result["residual"]["training_label"] == "DOWN"
    assert result["residual"]["observed_first"]["confirm_ns"] == 11 * NS


def test_short_excursion_before_acceptance_deadline_restarts_dwell():
    q = tape([0, 10 * NS - 1, 10 * NS, 20 * NS],
             [100.5, 101.1, 100.5, 100.5], nanoseconds=True)
    result = evaluate(complete(q))
    assert result["observed_first"]["onset_ns"] == 10 * NS
    assert result["observed_first"]["confirm_ns"] == 20 * NS


def test_timer_wins_before_same_time_publication_leaves_cell():
    result = evaluate(complete(tape([0, 10], [100.5, 102.])))
    assert result["first_training_label"] == "ACCEPT_IN"
    assert result["observed_first"]["confirm_ns"] == 10 * NS
    assert result["shadow_transitions"][1]["event"] == "PASS"


def test_partial_far_excursion_never_becomes_confirmed_state():
    q = complete(tape([0, 1, 3, 4], [100.5, 102., 101.1, 101.1]))
    result = evaluate(q)
    assert result["first_training_label"] == "NONE"
    assert result["shadow_transitions"] == []
    # A raw one-dollar movement is a different future question.
    assert result["residual"]["training_label"] == "UP"


@pytest.mark.parametrize("offset,event", [(-1, "PASS"), (0, "NONE"), (1, "NONE")])
def test_confirmations_at_exact_horizon_are_none(offset, event):
    prefix = [0, NS] + [t * NS for t in range(10, 291, 10)]
    q = tape(prefix + [297 * NS + offset, 300 * NS],
             [100.5] + [101.1] * (len(prefix)-1) + [102., 102.], nanoseconds=True)
    result = evaluate(q)
    assert result["first_training_label"] == event
    assert result["observed_first"]["confirm_ns"] == (300 * NS + offset if offset < 0 else 300 * NS)


def test_residual_touch_at_horizon_does_not_create_late_direction():
    clocks = [0, 1] + list(range(10, 301, 10))
    q = tape(clocks, [100.5] + [101.1] * (len(clocks)-2) + [102.])
    result = evaluate(q)
    assert result["first_training_label"] == "NONE"
    assert result["residual"]["training_label"] == "NONE"
    assert result["residual"]["observed_first"]["confirm_ns"] == 300 * NS


def test_same_nanosecond_later_ordinal_is_future_but_origin_is_not():
    q = complete(tape([0, 0, 1], [100.5, 102., 102.]))
    result = evaluate(q)
    assert result["residual"]["observed_first"]["event"] == "UP"
    assert result["residual"]["observed_first"]["confirm_ns"] == 0
    assert result["residual"]["observed_first"]["source_ordinal"] == 1
    assert result["observed_first"]["confirm_ns"] == 3 * NS
    assert result["first_training_label"] == "PASS"


def test_no_preorigin_dwell_can_satisfy_future_acceptance():
    q = complete(tape([0, 9, 10], [100.5, 100.5, 100.5]), end=310)
    result = evaluate(q, origin=2, coverage=310 * NS)
    assert result["observed_first"]["confirm_ns"] == 20 * NS
    assert result["maturity_ns"] == 310 * NS


@pytest.mark.parametrize("break_kind", ["invalid", "epoch", "crossed_ask"])
def test_break_before_confirmation_is_unknown_and_cannot_recover(break_kind):
    q = complete(tape([0, 1, 2, 3], [100.5, 102., 102., 102.]))
    if break_kind == "invalid":
        q.loc[2, "valid"] = False
    elif break_kind == "epoch":
        q.loc[2, "epoch"] = 2
    else:
        q.loc[2, "ask_nano"] = q.loc[2, "bid_nano"]
    result = evaluate(q)
    assert result["observed_first"]["event"] == "UNKNOWN"
    assert result["first_training_label"] == "UNKNOWN"
    assert result["censor_ns"] == 2 * NS
    assert not result["full_horizon_known"]
    # A separately observed earlier touch remains a fact, but cannot enter full-H training.
    assert result["residual"]["observed_first"]["event"] == "UP"
    assert result["residual"]["training_label"] == "UNKNOWN"


def test_known_early_event_survives_later_break_but_training_stays_unknown():
    q = tape([0, 1, 5, 6], [100.5, 102., 102., 102.], valid=[True, True, True, False])
    result = evaluate(q)
    assert result["observed_first"]["event"] == "PASS"
    assert result["observed_first"]["confirm_ns"] == 4 * NS
    assert result["censor_ns"] == 6 * NS
    assert result["first_training_label"] == "UNKNOWN"
    assert result["maturity_ns"] == 300 * NS


def test_strict_quote_age_boundary_censors_even_same_time_valid_renewal():
    result = evaluate(tape([0, 30, 40], [100.5, 100.5, 100.5]))
    assert result["observed_first"]["event"] == "ACCEPT_IN"
    assert result["censor_ns"] == 30 * NS
    assert result["censor_reason"] == "QUOTE_AGE_EXPIRED"
    assert not result["full_horizon_known"]


def test_age_expiry_has_priority_over_same_time_confirmation():
    config = TargetConfig(max_quote_age_seconds=10)
    result = evaluate(tape([0, 10], [100.5, 100.5]), config=config)
    assert result["observed_first"]["event"] == "UNKNOWN"
    assert result["censor_ns"] == 10 * NS
    assert result["shadow_transitions"] == []


def test_partial_reveal_has_no_none_or_mature_training_label():
    q = complete(tape([0, 1], [100.5, 101.1]))
    result = evaluate(q, coverage=5 * NS)
    assert result["observed_first"]["event"] == "UNKNOWN"
    assert result["residual"]["observed_first"]["event"] == "UNKNOWN"
    assert result["first_training_label"] == "UNKNOWN"
    assert not result["full_horizon_known"]
    assert result["censor_ns"] is None
    assert result["observed_until_ns"] == 5 * NS
    assert "probabilities" not in result


def test_tail_without_coverage_or_freshness_cannot_be_none():
    q = tape([0, 1], [100.5, 101.1])
    result = evaluate(q, coverage=300 * NS)
    assert result["first_training_label"] == "UNKNOWN"
    assert result["censor_ns"] == 31 * NS
    partial = evaluate(q, coverage=20 * NS)
    assert partial["first_training_label"] == "UNKNOWN"
    assert partial["censor_ns"] is None


def test_initial_prefix_does_not_depend_on_future_path():
    q = complete(tape([0, 1], [100.5, 102.]))
    changed = q.copy()
    changed.loc[1:, "bid_nano"] = 500 * NS
    changed.loc[1:, "ask_nano"] = 500 * NS + TICK
    changed.loc[1:, "valid"] = False
    before = evaluate(q, coverage=0)
    after = evaluate(changed, coverage=0)
    assert before == after
    assert before["observed_first"]["event"] == "UNKNOWN"
    assert before["shadow_transitions"] == []


def test_invalid_publication_at_horizon_remains_unknown_full_interval():
    q = tape(list(range(0, 301, 10)), [100.5] + [101.1] * 30)
    q.loc[len(q)-1, "valid"] = False
    result = evaluate(q)
    assert not result["full_horizon_known"]
    assert result["first_training_label"] == "UNKNOWN"
    assert result["censor_ns"] == 300 * NS


def test_array_mapping_and_dataframe_results_are_identical_json_safe():
    q = complete(tape([0, 1], [100.5, 102.]))
    expected = evaluate(q)
    actual = evaluate(quote_arrays(q))
    assert actual == expected
    assert json.loads(json.dumps(actual, allow_nan=False)) == actual


@pytest.mark.parametrize("field,value", [("origin_index", True), ("origin_index", 0.),
                                          ("approach_side", 0), ("coverage_end_ns", 300.),
                                          ("zone_low_nano", LOW + 1)])
def test_integer_origin_and_geometry_contract_is_enforced(field, value):
    q = tape([0, 1], [100.5, 100.5])
    args = dict(origin_index=0, zone_low_nano=LOW, zone_high_nano=HIGH,
                approach_side=-1, coverage_end_ns=300 * NS)
    args[field] = value
    with pytest.raises(ValueError):
        evaluate_retest(q, **args)


def test_half_open_origin_and_equal_time_source_order_are_enforced():
    with pytest.raises(ValueError, match="in-cell"):
        evaluate(tape([0, 1], [101., 100.5]))
    q = tape([0, 0, 1], [100.5, 100.6, 100.6])
    q.loc[1, "source_ordinal"] = 0
    with pytest.raises(ValueError, match="source_ordinal"):
        evaluate(q)


def test_nanosecond_precision_is_preserved_at_realistic_epoch():
    offset = 1_787_040_000 * NS
    q = complete(tape([0, 1], [100.5, 102.]))
    q["available_ns"] += offset
    result = evaluate(q, coverage=offset + 300 * NS)
    assert result["observed_first"]["confirm_ns"] == offset + 4 * NS
    assert isinstance(result["observed_first"]["confirm_ns"], int)
    assert result["maturity_ns"] == offset + 300 * NS


def test_frozen_defaults_have_documented_units():
    assert DEFAULT_CONFIG.width_ticks * DEFAULT_CONFIG.tick_nano == NS
    assert DEFAULT_CONFIG.far_distance_ticks * DEFAULT_CONFIG.tick_nano == NS
    assert DEFAULT_CONFIG.residual_distance_ticks * DEFAULT_CONFIG.tick_nano == NS
    with pytest.raises(ValueError):
        TargetConfig(horizon_seconds=300.)


def test_random_paths_match_independent_maximal_run_definition():
    """A run table derives confirmations independently of the timer scanner."""
    rng = np.random.default_rng(81027)
    for _ in range(200):
        clocks = [0]
        while clocks[-1] < 300:
            clocks.append(min(300, clocks[-1] + int(rng.integers(1, 8))))
        bids = np.r_[100.5, rng.choice([98.9, 99.5, 100.2, 100.9, 101.2, 102.2], len(clocks)-1)]
        side = int(rng.choice([-1, 1]))
        q = tape(clocks, bids)
        result = evaluate(q, side=side)
        codes = []
        for bid in bids:
            if 100 <= bid < 101:
                codes.append("ACCEPT_IN")
            elif bid <= 99:
                codes.append("REJECT" if side == -1 else "PASS")
            elif bid >= 102:
                codes.append("REJECT" if side == 1 else "PASS")
            else:
                codes.append(None)
        # Maximal runs are segments with identical semantics. The quote at H
        # closes a run but cannot begin a new future event.
        expected = []
        start = 0
        for end in range(1, len(clocks)):
            if end != len(clocks)-1 and codes[end] == codes[start]:
                continue
            code = codes[start]
            duration = 10 if code == "ACCEPT_IN" else 3
            confirmation = clocks[start] + duration
            if code is not None and confirmation <= clocks[end] and confirmation < 300:
                expected.append((code, clocks[start] * NS, confirmation * NS))
            start = end
        actual = [(x["event"], x["onset_ns"], x["confirm_ns"]) for x in result["shadow_transitions"]]
        assert actual == expected
        assert result["first_training_label"] == (expected[0][0] if expected else "NONE")
        crossings = [(clocks[i] * NS, "UP" if bids[i] >= 101.5 else "DOWN")
                     for i in range(1, len(clocks)-1) if bids[i] >= 101.5 or bids[i] <= 99.5]
        assert result["residual"]["training_label"] == (crossings[0][1] if crossings else "NONE")
        if crossings:
            assert result["residual"]["observed_first"]["confirm_ns"] == crossings[0][0]
