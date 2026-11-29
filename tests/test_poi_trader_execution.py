"""Execution contract: causal publication clocks and unresolved positions."""

import json

import numpy as np
import pytest

from experiments.poi_trader_v1.execution import ExecutionConfig, simulate_trade


NS = 1_000_000_000


def tape(times, prices=None, spreads=None, valid=None, epoch=None):
    n = len(times)
    prices = [100.] * n if prices is None else prices
    spreads = [.1] * n if spreads is None else spreads
    bid = np.rint(np.asarray(prices) * NS).astype(np.int64)
    return dict(available_ns=np.rint(np.asarray(times) * NS).astype(np.int64),
                bid_nano=bid,
                ask_nano=bid + np.rint(np.asarray(spreads) * NS).astype(np.int64),
                valid=np.asarray([True] * n if valid is None else valid, bool),
                epoch=np.asarray([0] * n if epoch is None else epoch, np.int64),
                source_ordinal=np.arange(n, dtype=np.int64))


def run(q, side=1, **kwargs):
    coverage = kwargs.pop("coverage", 200 * NS)
    return simulate_trade(q, 0, side, coverage, **kwargs)


def test_entry_and_exit_strictly_after_latency_not_at_boundary():
    q = tape([0, .1, .100000001, 1, 1.1, 1.100000001],
             [100, 120, 100, 101.5, 110, 101.7])
    r = run(q)
    assert (r["status"], r["reason"]) == ("COMPLETE", "TAKE")
    assert r["entry_index"] == 2
    assert r["exit_index"] == 5
    assert r["gross_per_oz"] == pytest.approx(1.7)
    # Pending exit sees the worse/better path; it does not fill on the barrier.
    assert r["mfe_per_oz"] == 10


def test_exit_request_is_not_guaranteed_threshold_fill():
    q = tape([0, .2, 1, 1.2], [100, 100, 99, 97])
    r = run(q)
    assert r["reason"] == "STOP"
    assert r["trigger_price"] == 99
    assert r["exit_price"] == 97
    assert r["net_per_oz"] == -3
    assert r["mae_per_oz"] == -3
    assert r["stop_price"] == 99


def test_native_same_timestamp_ordinal_is_not_replaced_by_last():
    q = tape([0, .2, .2, .4], [100, 100, 102, 99])
    r = run(q)
    assert r["entry_index"] == 1
    assert r["trigger_index"] == 2
    assert r["entry_ns"] == r["trigger_ns"]
    assert r["entry_source_ordinal"] != r["trigger_source_ordinal"]
    assert r["net_per_oz"] == -1


@pytest.mark.parametrize("side", [-1, 1])
def test_bid_reflection_symmetry(side):
    movement = np.array([0, 0, .5, 1.5, 1.7])
    q = tape([0, .2, .5, 1, 1.2], 100 + side * movement)
    r = run(q, side)
    assert r["status"] == "COMPLETE"
    assert r["net_per_oz"] == pytest.approx(1.7)
    assert r["mfe_per_oz"] == pytest.approx(1.7)
    assert r["mae_per_oz"] == 0
    assert r["reason"] == "TAKE"


def test_bbo_entry_clock_same_but_barriers_anchor_actual_observation():
    q = tape([0, .2, 1, 1.2, 2, 2.2], [100, 100, 101.5, 101.6, 101.7, 101.8])
    clean, bbo = run(q), run(q, mode="bbo")
    assert clean["entry_index"] == bbo["entry_index"] == 1
    assert clean["entry_price"] == 100
    assert bbo["entry_price"] == 100.1
    assert clean["trigger_ns"] == NS
    assert bbo["trigger_ns"] == int(1.2 * NS)
    assert bbo["gross_per_oz"] == pytest.approx(1.6)
    assert bbo["net_per_oz"] == pytest.approx(1.3)
    assert bbo["entry_spread_per_oz"] == .1
    assert bbo["take_price"] == pytest.approx(101.6)
    assert bbo["mae_per_oz"] == pytest.approx(-.1)


def test_short_bbo_uses_bid_entry_and_ask_liquidation():
    q = tape([0, .2, 1, 1.2], [100, 100, 98.4, 98.3])
    r = run(q, -1, mode="bbo")
    assert r["entry_price"] == 100
    assert r["trigger_price"] == 98.5
    assert r["exit_price"] == 98.4
    assert r["gross_per_oz"] == pytest.approx(1.6)
    assert r["net_per_oz"] == pytest.approx(1.3)


def test_fees_and_explicit_slippage_do_not_change_barrier_requests():
    q = tape([0, .2, 1, 1.2], [100, 100, 101.6, 101.8])
    basic = run(q, mode="bbo")
    costly = run(q, mode="bbo", config=dict(fee_roundtrip_per_oz=7, slippage_ticks_per_fill=2))
    assert basic["trigger_ns"] == costly["trigger_ns"]
    assert basic["stop_price"] == costly["stop_price"]
    assert costly["entry_observation_price"] == 100.1
    assert costly["entry_price"] == pytest.approx(100.3)
    assert costly["exit_price"] == pytest.approx(101.6)
    assert costly["gross_per_oz"] == pytest.approx(1.3)
    assert costly["net_per_oz"] == pytest.approx(-5.7)
    # Same config is ignored for pure BID diagnostics.
    clean = run(q, config=dict(fee_roundtrip_per_oz=7, slippage_ticks_per_fill=2))
    assert clean["fee_per_oz"] == clean["slippage_per_oz"] == 0


def test_entry_timeout_is_known_empty_not_missing_trade():
    q = tape([0, .1, 3])
    r = run(q)
    assert (r["status"], r["reason"]) == ("EMPTY", "ENTRY_TIMEOUT")
    assert r["entry_index"] is None
    assert r["settled_ns"] == 2 * NS
    assert r["net_per_oz"] is None


def test_publication_at_pending_timeout_can_fill():
    q = tape([0, 2, 3, 3.2], [100, 100, 102, 102])
    r = run(q)
    assert r["status"] == "COMPLETE"
    assert r["entry_ns"] == 2 * NS


def test_coverage_before_entry_deadline_cannot_prove_empty():
    q = tape([0, .1, 3])
    r = run(q, coverage=NS)
    assert (r["status"], r["reason"]) == ("CENSORED", "COVERAGE")
    assert r["settled_ns"] is None
    assert r["censor_ns"] == NS


@pytest.mark.parametrize("kind,reason", [("valid", "INVALID_QUOTE"), ("epoch", "EPOCH_CHANGE")])
def test_bad_publication_during_latency_is_not_skipped(kind, reason):
    q = tape([0, .05, .2, 1, 1.2], [100, 100, 100, 102, 102])
    q[kind][1] = False if kind == "valid" else 1
    r = run(q)
    assert (r["status"], r["reason"]) == ("CENSORED", reason)
    assert r["entry_index"] is None
    assert r["censor_ns"] == int(.05 * NS)


def test_exact_quote_age_gap_censors_and_later_recovery_cannot_repair():
    q = tape([0, .2, 30.2, 31, 31.2], [100, 100, 100, 102, 102])
    r = run(q)
    assert r["status"] == "CENSORED"
    assert r["reason"] == "QUOTE_AGE_EXPIRED"
    assert r["entry_index"] == 1
    assert r["censor_ns"] == int(30.2 * NS)
    assert r["censor_source_ordinal"] is None
    assert r["censor_index"] is None
    assert r["net_per_oz"] is None
    assert r["settled_ns"] is None


def test_exit_timeout_keeps_unresolved_position():
    q = tape([0, .2, 1, 1.1, 4], [100, 100, 102, 102, 102])
    r = run(q)
    assert (r["status"], r["reason"]) == ("CENSORED", "EXIT_TIMEOUT")
    assert r["trigger_reason"] == "TAKE"
    assert r["entry_index"] == 1
    assert r["settled_ns"] is None
    assert r["exit_index"] is None
    assert r["gross_per_oz"] is None


def test_hold_timer_before_same_time_publication_and_latency_from_timer():
    q = tape([0, .2, 1, 2.2, 2.3, 2.300000001], [100, 100, 100, 102, 101, 100.7])
    r = run(q, config=dict(max_hold_seconds=2))
    assert (r["status"], r["reason"]) == ("COMPLETE", "TIME")
    assert r["trigger_ns"] == int(2.2 * NS)
    assert r["trigger_index"] == 2  # quote at 1s, timer before 2.2s quote
    assert r["exit_index"] == 5
    assert r["mfe_per_oz"] == 2
    assert r["net_per_oz"] == pytest.approx(.7)


def test_invalid_quote_at_hold_deadline_censors_even_after_timer_request():
    q = tape([0, .2, 1, 2.2, 2.4], valid=[True, True, True, False, True])
    r = run(q, config=dict(max_hold_seconds=2))
    assert (r["status"], r["reason"]) == ("CENSORED", "INVALID_QUOTE")
    assert r["trigger_reason"] == "TIME"
    assert r["net_per_oz"] is None


def test_invalid_at_entry_timeout_not_known_empty():
    q = tape([0, .1, 2, 3], valid=[True, True, False, True])
    r = run(q)
    assert (r["status"], r["reason"]) == ("CENSORED", "INVALID_QUOTE")


@pytest.mark.parametrize("kind,reason", [("valid", "INVALID_QUOTE"), ("epoch", "EPOCH_CHANGE")])
def test_same_time_censor_identifies_exact_offending_native_publication(kind, reason):
    q = tape([0, .2, 1, 1, 1, 1.2])
    q[kind][3] = False if kind == "valid" else 1
    r = run(q)
    assert (r["status"], r["reason"]) == ("CENSORED", reason)
    assert r["censor_ns"] == NS
    assert r["censor_index"] == 3
    assert r["censor_source_ordinal"] == 3
    # Earlier same-time publication has not revealed the source break yet;
    # a timestamp-last search would incorrectly attribute it to ordinal 4.
    assert (NS, 2) < (r["censor_ns"], r["censor_source_ordinal"]) < (NS, 4)


def test_timer_decision_uses_exact_visible_prefix():
    q = tape([0, 1, 1.2, 2, 2.2], [100, 100, 100, 102, 102])
    r = run(q, decision_ns=NS)
    assert r["decision_index"] == 0
    assert r["entry_index"] == 2
    with pytest.raises(ValueError, match="omits"):
        run(q, decision_ns=int(1.1 * NS))


def test_completed_trade_independent_of_future_quality_and_price():
    q = tape([0, .2, 1, 1.2, 2, 3], [100, 100, 102, 102, 100, 100])
    before = run(q)
    q["valid"][4:] = False
    q["bid_nano"][4:] = 1
    q["source_ordinal"][4:] = -100
    after = run(q)
    assert before == after
    json.dumps(after, allow_nan=False)


def test_malformed_equal_timestamp_order_rejected_locally():
    q = tape([0, .2, .2, 1, 1.2], [100, 100, 102, 102, 102])
    q["source_ordinal"][2] = q["source_ordinal"][1]
    with pytest.raises(ValueError, match="ordinal order"):
        run(q)


def test_frame_and_mapping_agree():
    import pandas as pd
    q = tape([0, .2, 1, 1.2], [100, 100, 102, 102])
    assert run(q) == run(pd.DataFrame(q))


def test_random_supported_paths_match_independent_vector_barrier_reference():
    """An independently indexed oracle, not a second event-loop implementation."""
    rng = np.random.default_rng(731)
    times = np.arange(40) * .25
    for _ in range(50):
        bids = 100 + np.r_[0, np.cumsum(rng.integers(-7, 8, 39))] * .1
        spreads = rng.integers(1, 5, 40) * .1
        q = tape(times, bids, spreads)
        ts = q["available_ns"]
        for mode in ("bid", "bbo"):
            for side in (-1, 1):
                cfg = dict(max_hold_seconds=2, slippage_ticks_per_fill=1,
                           fee_roundtrip_per_oz=.7)
                r = run(q, side, mode=mode, config=cfg)
                entry_index = 1
                entry = q["ask_nano" if mode == "bbo" and side == 1 else "bid_nano"][entry_index]
                marks = side * (q["ask_nano" if mode == "bbo" and side == -1 else "bid_nano"] - entry)
                due = ts[entry_index] + 2 * NS
                before_timer = np.flatnonzero((np.arange(len(ts)) >= entry_index) & (ts < due))
                crossed = before_timer[(marks[before_timer] <= -NS) | (marks[before_timer] >= int(1.5 * NS))]
                if len(crossed):
                    trigger = crossed[0]
                    request_ns = ts[trigger]
                    reason = "STOP" if marks[trigger] <= -NS else "TAKE"
                else:
                    request_ns, reason = due, "TIME"
                    trigger = before_timer[-1]
                exit_index = np.flatnonzero(ts > request_ns + int(.1 * NS))[0]
                raw = marks[exit_index] / NS
                gross = raw - (.2 if mode == "bbo" else 0)
                net = gross - (.7 if mode == "bbo" else 0)
                assert r["status"] == "COMPLETE"
                assert r["entry_index"] == entry_index
                assert r["trigger_index"] == trigger
                assert r["trigger_ns"] == request_ns
                assert r["reason"] == reason
                assert r["exit_index"] == exit_index
                assert r["gross_per_oz"] == pytest.approx(gross)
                assert r["net_per_oz"] == pytest.approx(net)
                assert r["mae_per_oz"] == pytest.approx(min(0, min(marks[entry_index:exit_index + 1])) / NS)
                assert r["mfe_per_oz"] == pytest.approx(max(0, max(marks[entry_index:exit_index + 1])) / NS)


@pytest.mark.parametrize("config", [dict(latency_ms=2000), dict(stop_ticks=0),
                                    dict(max_quote_age_seconds=0), dict(quantity_oz=np.nan)])
def test_invalid_execution_config(config):
    with pytest.raises(ValueError):
        ExecutionConfig(**config)
