"""Frozen mechanical policy: decisions from native prefixes, no future teacher."""
import json

import numpy as np
import pandas as pd
import pytest

from experiments.poi_trader_v1.policy import NS, TICK, evaluate_contact, quote_arrays


ORIGIN = 1_787_558_400 * NS  # 2026-08-24 08:00:00 UTC


def past(**changes):
    visits = [dict(start_ns=ORIGIN-(100-i*25)*NS, end_ns=ORIGIN-(80-i*25)*NS,
                   dwell_seconds=10.) for i in range(3)]
    value = dict(origin_id="fixed-place:contact", t_ns=ORIGIN, source_ordinal=0,
                 origin_index=0, zone_low_nano=100*NS, zone_high_nano=101*NS,
                 approach_side=-1, prior_visits=3, previous_dwell_seconds=10.,
                 absence_seconds=30., prior_visits_json=json.dumps(visits))
    value.update(changes)
    return value


def tape(times, bid, *, spread_ticks=1, valid=None, epochs=None, nanoseconds=False):
    times = np.asarray(times, dtype=np.int64) * (1 if nanoseconds else NS)
    bid = np.rint(np.asarray(bid)*NS).astype(np.int64)
    spread = np.asarray(spread_ticks, dtype=np.int64)*TICK
    return pd.DataFrame(dict(available_ns=ORIGIN+times, bid_nano=bid,
                             ask_nano=bid+spread, valid=np.ones(len(bid), dtype=bool) if valid is None else np.asarray(valid, dtype=bool),
                             epoch=np.ones(len(bid), dtype=np.int64) if epochs is None else np.asarray(epochs, dtype=np.int64),
                             source_ordinal=np.arange(len(bid), dtype=np.int64)))


def run(q, *, x=None, coverage=60, cutoff=None):
    return evaluate_contact(q, past() if x is None else x, ORIGIN+int(coverage*NS),
                            signal_cutoff_ns=cutoff)


@pytest.mark.parametrize("side,price,physical", [(-1, 99.8, -1), (1, 101.2, 1)])
def test_reflected_rejection_uses_approach_side(side, price, physical):
    result = run(tape([0, 1, 3], [100.5, price, price]), x=past(approach_side=side))
    assert result["status"] == "SIGNAL"
    assert result["tactic"] == "REJECTION"
    assert result["side"] == physical
    assert result["decision_ns"] == ORIGIN+3*NS
    assert result["decision_index"] == 2
    assert result["decision_ordinal"] == 2
    assert result["decision_bid_nano"] == round(price*NS)
    assert result["accepted_in_ns"] is None
    assert result["qualified"] and result["observed"]


@pytest.mark.parametrize("side,price,physical", [(-1, 101.2, 1), (1, 99.8, -1)])
def test_acceptance_then_break_requires_known_acceptance(side, price, physical):
    result = run(tape([0, 10, 12], [100.5, price, price]), x=past(approach_side=side))
    assert result["status"] == "SIGNAL"
    assert result["tactic"] == "ACCEPT_BREAK"
    assert result["side"] == physical
    assert result["accepted_in_ns"] == ORIGIN+10*NS
    assert result["decision_ns"] == ORIGIN+12*NS
    acceptance = next(x for x in result["trace"] if x["event"] == "ACCEPTED_IN")
    assert acceptance["index"] == 0  # a causal supported clock, no future quote read
    assert acceptance["t_ns"] < result["decision_ns"]


def test_all_failed_qualification_gates_are_returned_at_origin():
    history = json.loads(past()["prior_visits_json"])
    for item in history:
        item["dwell_seconds"] = 5.
    x = past(prior_visits=2, previous_dwell_seconds=5., absence_seconds=4000.,
             prior_visits_json=json.dumps(history))
    result = run(tape([0, 1, 3], [100.5, 99.8, 99.8]), x=x)
    assert result["status"] == "WAIT" and not result["qualified"]
    assert result["decision_ns"] == ORIGIN
    assert result["side"] == 0 and result["tactic"] is None
    assert set(result["qualification"]["failed_gates"]) == {
        "prior_visits", "previous_dwell_seconds", "recent_three_dwell_seconds", "previous_departure_age_seconds"}
    assert len(result["gates"]) == 5
    assert len(result["trace"]) == 1


@pytest.mark.parametrize("bad_history", ["not json", "[]", "null"])
def test_missing_history_is_not_zero_evidence_that_passes(bad_history):
    result = run(tape([0], [100.5]), x=past(prior_visits_json=bad_history))
    assert not result["qualified"]
    assert "completed_history_known" in result["qualification"]["failed_gates"]


def test_future_or_duplicated_history_cannot_qualify():
    history = json.loads(past()["prior_visits_json"])
    history[-1]["end_ns"] = ORIGIN
    result = run(tape([0], [100.5]), x=past(prior_visits_json=json.dumps(history)))
    assert not result["qualified"]
    history = [json.loads(past()["prior_visits_json"])[0]]*3
    result = run(tape([0], [100.5]), x=past(prior_visits_json=json.dumps(history)))
    assert not result["qualified"]


def test_fast_pass_waits_even_if_later_path_would_be_profitable():
    q = tape([0, 1, 3, 10, 20, 22], [100.5, 101.2, 101.2, 100.5, 101.2, 110.])
    result = run(q)
    assert result["status"] == "WAIT"
    assert result["reason"] == "FAST_PASS_WITHOUT_ACCEPTANCE"
    assert result["decision_ns"] == ORIGIN+3*NS
    assert result["qualified"]
    assert all(x["t_ns"] <= result["decision_ns"] for x in result["trace"])


def test_native_publication_confirmation_never_backdates_timer():
    q = tape([0, 1, 4], [100.5, 99.8, 99.8])
    before = run(q, coverage=3)
    assert before["status"] == "WATCH" and not before["observed"]
    assert before["reason"] == "WAITING_FOR_CONFIRMATION"
    confirmed = run(q, coverage=4)
    assert confirmed["status"] == "SIGNAL"
    assert confirmed["decision_ns"] == ORIGIN+4*NS
    assert confirmed["decision_ns"] != ORIGIN+3*NS


def test_adverse_publication_at_nominal_confirmation_cancels():
    result = run(tape([0, 1, 3], [100.5, 99.8, 100.5]), coverage=3)
    assert result["status"] == "WATCH"
    assert result["reason"] == "WAITING_FOR_REACTION"
    assert result["trace"][-1]["event"] == "REACTION_CANCELLED"
    assert not any(x["event"] == "SIGNAL" for x in result["trace"])


def test_reaction_timer_restarts_after_return_before_confirmation():
    q = tape([0, 1, 2, 3, 4, 5], [100.5, 99.8, 100.5, 99.8, 99.8, 99.8])
    result = run(q)
    assert result["decision_ns"] == ORIGIN+5*NS
    assert result["reaction_onset_ns"] == ORIGIN+3*NS
    assert sum(x["event"] == "REJECTION_PENDING" for x in result["trace"]) == 2


def test_inside_time_resets_on_an_excursion_before_acceptance():
    q = tape([0, 9, 10, 19, 20, 22], [100.5, 101.1, 100.5, 100.5, 101.2, 101.2])
    result = run(q)
    assert result["status"] == "SIGNAL" and result["tactic"] == "ACCEPT_BREAK"
    assert result["accepted_in_ns"] == ORIGIN+20*NS
    assert result["decision_ns"] == ORIGIN+22*NS


@pytest.mark.parametrize("spread,status", [(3, "SIGNAL"), (4, "WAIT")])
def test_spread_is_measured_only_on_first_confirmation_and_never_retried(spread, status):
    q = tape([0, 1, 3, 5], [100.5, 99.8, 99.8, 99.8], spread_ticks=[8, 1, spread, 1])
    result = run(q)
    assert result["qualified"]  # origin spread does not erase the qualified control cohort
    assert result["status"] == status
    assert result["decision_ns"] == ORIGIN+3*NS
    if status == "WAIT":
        assert result["reason"] == "SPREAD"
    assert result["gates"][-1]["actual"] == spread


@pytest.mark.parametrize("kind,reason", [("invalid", "INVALID_QUOTE"), ("epoch", "EPOCH_CHANGE"), ("crossed", "INVALID_QUOTE")])
def test_support_failure_abandons_watch_without_recovery(kind, reason):
    q = tape([0, 1, 2, 3, 4], [100.5, 99.8, 99.8, 99.8, 99.8])
    if kind == "invalid":
        q.loc[2, "valid"] = False
    elif kind == "epoch":
        q.loc[2, "epoch"] = 2
    else:
        q.loc[2, "ask_nano"] = q.loc[2, "bid_nano"]
    result = run(q)
    assert result["status"] == "UNSUPPORTED"
    assert result["reason"] == reason
    assert result["decision_ns"] == ORIGIN+2*NS
    assert result["trace"][-1]["event"] == "ABANDON"


def test_exact_quote_age_expiry_censors_before_fresh_publication():
    result = run(tape([0, 30, 32], [100.5, 99.8, 99.8]))
    assert result["status"] == "UNSUPPORTED"
    assert result["reason"] == "QUOTE_AGE_EXPIRED"
    assert result["decision_ns"] == ORIGIN+30*NS
    assert result["accepted_in_ns"] == ORIGIN+10*NS


def test_watch_and_session_deadlines_win_equal_native_confirmation():
    q = tape([0, 20, 40, 58, 60], [100.5, 100.5, 100.5, 99.8, 99.8])
    result = run(q)
    assert result["status"] == "WAIT" and result["reason"] == "WATCH_EXPIRED"
    assert result["decision_ns"] == ORIGIN+60*NS
    assert result["decision_index"] == 3  # final quote at deadline was not read
    q = tape([0, 1, 3], [100.5, 99.8, 99.8])
    result = run(q, cutoff=ORIGIN+3*NS)
    assert result["reason"] == "SESSION_CUTOFF"
    assert result["decision_ns"] == ORIGIN+3*NS


def test_incomplete_fresh_prefix_returns_watch_not_fabricated_expiry():
    q = tape([0, 10, 20], [100.5]*3)
    result = run(q, coverage=25)
    assert result["status"] == "WATCH" and not result["observed"]
    assert result["decision_ns"] == ORIGIN+25*NS
    assert result["accepted_in_ns"] == ORIGIN+10*NS
    assert result["trace"][-1]["event"] == "ACCEPTED_IN"


def test_source_ends_before_deadline_with_stale_quote_is_unsupported():
    result = run(tape([0, 1], [100.5, 100.5]), coverage=60)
    assert result["status"] == "UNSUPPORTED"
    assert result["decision_ns"] == ORIGIN+31*NS


def test_later_same_time_ordinal_is_future_but_initial_screen_excludes_it():
    q = tape([0, 0, 2], [100.5, 99.8, 99.8])
    initial = run(q, coverage=0)
    assert initial["status"] == "WATCH"
    assert len(initial["trace"]) == 1
    observed = run(q, coverage=.000000001)
    assert observed["status"] == "WATCH"
    assert observed["trace"][-1]["ordinal"] == 1
    assert observed["trace"][-1]["t_ns"] == ORIGIN
    complete = run(q)
    assert complete["status"] == "SIGNAL"
    assert complete["decision_ns"] == ORIGIN+2*NS


def test_future_poison_does_not_change_an_already_issued_decision():
    q = tape([0, 1, 3, 5, 10, 15], [100.5, 99.8, 99.8, 100.5, 102., 105.])
    original = run(q)
    changed = q.copy()
    changed.loc[3:, "bid_nano"] = 1
    changed.loc[3:, "ask_nano"] = 0
    changed.loc[3:, "valid"] = False
    assert run(changed) == original
    assert run(q.iloc[:3], coverage=3) == original


def test_initial_prefix_is_invariant_even_to_same_time_future_poison():
    q = tape([0, 0, 2], [100.5, 99.8, 99.8])
    changed = q.copy()
    changed.loc[1:, "valid"] = False
    changed.loc[1:, "bid_nano"] = 1000*NS
    assert run(q, coverage=0) == run(changed, coverage=0)


def test_global_indices_and_array_mapping_json_are_preserved():
    q = tape([-10, -5, 0, 1, 3], [99., 99.5, 100.5, 99.8, 99.8])
    x = past(origin_index=2, source_ordinal=2)
    expected = run(q, x=x)
    actual = evaluate_contact(quote_arrays(q), x, ORIGIN+60*NS)
    assert actual == expected
    assert actual["decision_index"] == 4
    assert actual["trace"][0]["index"] == 2
    assert json.loads(json.dumps(actual, allow_nan=False)) == actual


def test_origin_and_native_order_are_not_reconstructed_from_timestamp():
    q = tape([0, 0, 2], [100.5, 99.8, 99.8])
    with pytest.raises(ValueError, match="exact native"):
        run(q, x=past(source_ordinal=1))
    q.loc[1, "source_ordinal"] = 0
    with pytest.raises(ValueError, match="total native"):
        run(q)


def test_cutoff_at_or_before_contact_is_immediate_wait():
    result = run(tape([0, 1, 3], [100.5, 99.8, 99.8]), cutoff=ORIGIN)
    assert result["status"] == "WAIT"
    assert result["reason"] == "SESSION_CUTOFF"
    assert result["decision_ns"] == ORIGIN
    assert result["qualified"]


def test_registered_loose_place_control_allows_one_visit_and_zero_dwell_minima():
    q = tape([0, 1, 3], [100.5, 99.8, 99.8])
    history = json.loads(past()["prior_visits_json"])[-1:]
    history[0]["dwell_seconds"] = 0.
    x = past(prior_visits=1, previous_dwell_seconds=0., absence_seconds=4000.,
             prior_visits_json=json.dumps(history))
    primary = run(q, x=x)
    assert not primary["qualified"]
    loose = evaluate_contact(q, x, ORIGIN+60*NS, config=dict(
        min_prior_visits=1, min_previous_dwell_seconds=0,
        min_recent_three_dwell_seconds=0, max_previous_departure_age_seconds=86400))
    assert loose["qualified"]
    assert loose["status"] == "SIGNAL"
    assert loose["qualification"]["recent_visits"] == 1
    assert loose["qualification"]["recent_three_dwell_seconds"] == 0
