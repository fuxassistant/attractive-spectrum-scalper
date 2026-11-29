"""Practical target/gradient checks, including observations near hard time edges."""
import json

import numpy as np
import pytest
from scipy.special import softmax

from experiments.opening_potential_v1.model import path_loss_grad
from experiments.opening_potential_v1.targets import NS, evaluate_origin
from experiments.trader_replay_v1.loss_lab import (
    inspect_heads, inspect_loss, inspect_mean, inspect_retention,
    prefix_label, state_from_event, temporal_boundary_audit,
)


P = np.array([.24, .13, .08, .12, .19, .07, .17])


@pytest.mark.parametrize("target", range(7))
def test_visible_loss_and_each_gradient_match_trained_objective(target):
    view = inspect_loss(P, target)
    expected_loss, expected_gradient = path_loss_grad(np.log(P)[None, :], np.array([target]))
    assert view["loss"] == pytest.approx(expected_loss, abs=1e-12)
    np.testing.assert_allclose(view["gradient"], expected_gradient[0], atol=1e-12)
    assert view["gradient_check"]["passed"]
    assert sum(view["gradient"]) == pytest.approx(0., abs=1e-12)
    assert sum(c["weighted"] for c in view["components"].values()) == pytest.approx(view["loss"])
    np.testing.assert_allclose(np.sum(list(view["component_gradients"].values()), axis=0), view["gradient"], atol=1e-12)
    assert view["after_step"]["loss"] < view["loss"]
    assert view["after_step"]["probabilities"][target] > P[target]
    assert json.loads(json.dumps(view, allow_nan=False))["target"]["index"] == target


def test_curve_is_logit_slice_not_independent_probability_or_market_gradient():
    view = inspect_loss(P, 0, focus_index=4)
    center = view["curve"][32]
    assert center["logit_offset"] == 0
    assert center["probability"] == pytest.approx(P[4])
    assert center["loss"] == pytest.approx(view["loss"])
    assert center["gradient"] == pytest.approx(view["gradient"][4])
    before = view["curve"][31]
    after = view["curve"][33]
    slope = (after["loss"] - before["loss"]) / (after["logit"] - before["logit"])
    assert slope == pytest.approx(center["gradient"], abs=3e-4)
    assert "logits" in view["gradient_coordinate"]


def test_event_component_pushes_wrong_event_down_but_time_head_cares_about_order():
    view = inspect_loss(P, 1)
    event = np.array(view["component_gradients"]["event_nll"])
    assert (event[:3] < 0).all()
    assert (event[3:] > 0).all()
    near = inspect_loss([.01, .90, .01, .01, .01, .01, .05], 0)
    far = inspect_loss([.01, .01, .90, .01, .01, .01, .05], 0)
    assert near["components"]["joint_nll"]["raw"] == pytest.approx(far["components"]["joint_nll"]["raw"])
    assert near["components"]["event_nll"]["raw"] == pytest.approx(far["components"]["event_nll"]["raw"])
    assert near["components"]["time_rps"]["raw"] < far["components"]["time_rps"]["raw"]


def test_unknown_is_no_gradient_not_timeout_or_zero_reward():
    result = inspect_heads(P, -1, retention_probabilities=[.2] * 5,
                           predicted_clean_R=.4, realized_clean_R=float("nan"),
                           predicted_economic_R=.1, realized_economic_R=None)
    for name in ("path", "retention", "clean_mean", "economic_mean"):
        assert result[name]["status"] == "unknown"
        assert result[name]["loss"] is None
        assert result[name]["gradient"] is None
    assert result["path"]["curve"] == []
    assert result["combined_loss"] is None
    json.dumps(result, allow_nan=False)


def test_floor_and_normalization_are_visible_and_finite():
    result = inspect_loss([0, 0, 0, 0, 0, 0, 4], 0)
    assert result["input_adjustment"]["normalized"]
    assert result["input_adjustment"]["floor_applied"]
    assert result["gradient_check"]["passed"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("probabilities,target", [([1] * 6, 0), ([-1] + [1] * 6, 0),
    ([0] * 7, 0), ([float("nan")] * 7, 0), (P, 7), (P, 1.1), (P, True)])
def test_invalid_inputs_cannot_masquerade_as_valid_forecast(probabilities, target):
    with pytest.raises(ValueError):
        inspect_loss(probabilities, target)


def test_separate_retention_and_mean_heads_have_their_own_coordinates():
    retention = inspect_retention([.1, .2, .3, .15, .25], 4)
    np.testing.assert_allclose(retention["gradient"], [.1, .2, .3, .15, -.75])
    assert retention["loss"] == pytest.approx(-np.log(.25))
    clean = inspect_mean(.2, -1.2)
    assert clean["loss"] == pytest.approx(.98)
    assert clean["gradient"] == pytest.approx(1.4)
    assert clean["after_step"]["prediction_R"] == pytest.approx(-.5)
    assert "predicted mean" in clean["gradient_coordinate"]
    # Zero actually realized is a known outcome, unlike a missing/censored value.
    assert inspect_mean(.2, 0.)["status"] == "known"


@pytest.mark.parametrize("event,offset", [("TAKE", 0), ("STOP", 3)])
def test_hard_time_edges_exactly_match_the_documented_target(event, offset):
    assert state_from_event(event, 60) == offset
    assert state_from_event(event, 60 + 1e-6) == offset + 1
    assert state_from_event(event, 180) == offset + 1
    assert state_from_event(event, 180 + 1e-6) == offset + 2
    assert state_from_event(event, 300 - 1e-6) == offset + 2
    assert state_from_event(event, 300) == 6


def _native_event_at(seconds, sign=1):
    # Genuine quote replay, with <=10 s gaps and exclusive source coverage.
    origin_ns = 1_000 * NS
    event_ns = origin_ns + round(seconds * NS)
    times = np.unique(np.r_[origin_ns + np.arange(0, 311, 10, dtype=np.int64) * NS, event_ns])
    prices = np.where(times >= event_ns, 100 * NS + sign * NS, 100 * NS)
    arrays = (times, prices, prices + 100_000_000, np.ones(len(times), bool), np.zeros(len(times), np.int64))
    return evaluate_origin(arrays, {"t_ns": origin_ns, "side": 1, "amplitude": 2., "origin_id": "boundary"}, int(times[-1]) + 1)[0]


@pytest.mark.parametrize("seconds", [60 - 1e-6, 60, 60 + 1e-6, 180, 180 + 1e-6, 300 - 1e-6, 300])
@pytest.mark.parametrize("sign,event", [(1, "TAKE"), (-1, "STOP")])
def test_boundary_label_against_real_native_target_builder(seconds, sign, event):
    row = _native_event_at(seconds, sign)
    assert row["full_horizon_known"]
    assert row["clean_state_index"] == state_from_event(event, seconds)
    if seconds == 300:
        assert row["clean_action_event"] == "TIMEOUT"
        assert row["terminal_R"] == sign  # horizon quote describes shadow path


def test_prefix_is_not_trained_early_and_later_support_can_invalidate_target():
    before = prefix_label("TAKE", 42, 41)
    after = prefix_label("TAKE", 42, 42)
    assert before["observed_action_event"] == "PENDING"
    assert before["observed_event_seconds"] is None
    assert after["observed_action_event"] == "TAKE"
    assert after["training_state_index"] == -1
    assert not after["target_released"]
    mature = prefix_label("TAKE", 42, 300)
    assert mature["training_state_index"] == 0
    censored = prefix_label("TAKE", 42, 300, support_known=False)
    assert censored["observed_action_event"] == "TAKE"
    assert censored["training_state_index"] == -1
    assert censored["target_released"]


def test_audit_exposes_discontinuous_targets_without_claiming_time_derivative():
    audit = temporal_boundary_audit(P)
    rows = audit["rows"]
    assert len(rows) == 18
    assert rows[0]["target_state"] == rows[1]["target_state"] == 0
    assert rows[2]["target_state"] == 1
    assert rows[1]["loss"] != rows[2]["loss"]
    assert rows[7]["target_state"] == 6  # exactly H: TIMEOUT wins
    assert "not event time" in audit["note"]
    json.dumps(audit, allow_nan=False)


def test_zero_update_is_identity():
    result = inspect_loss(P, 5, learning_rate=0)
    np.testing.assert_allclose(result["after_step"]["probabilities"], P, atol=1e-15)
    assert result["after_step"]["delta_loss"] == 0


def test_expected_gradient_is_zero_when_forecast_equals_generating_distribution():
    # Proper score: the expectation of per-example forces vanishes at truth.
    gradients = np.array([inspect_loss(P, y)["gradient"] for y in range(7)])
    np.testing.assert_allclose(P @ gradients, np.zeros(7), atol=1e-14)
