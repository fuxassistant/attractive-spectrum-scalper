"""Chronological preprocessing, cohort weights, and mature online corrections."""
import numpy as np
import pandas as pd
import pytest

from experiments.relative_episode_v1.loss import (
    EVENTS, STATES, distribution_marginals, encode_outcome, loss_and_grad,
)
from experiments.relative_episode_v1.study import (
    Transform, adapt, cohort_weights, row_scores,
)


NS = 1_000_000_000
EVENT_INDEX = np.array([EVENTS.index(s[0]) for s in STATES])
LABELS = dict(
    NONE=0,
    DEEP=encode_outcome("DEEP", 1, 1, 0),
    EXTEND=encode_outcome("EXTEND", 1, 0, 1),
)
CFG = dict(history_trading_days=2, prior_episodes=3, minimum_episodes=1)


def record(ident, stamp, event="DEEP", *, symbol="GCQ6", scale="local",
           phase="DRIVE", horizon=300, split="validation", known=True,
           excluded=False, episode=None):
    now = int(pd.Timestamp(stamp, tz="UTC").value)
    return dict(
        origin_id=ident, episode_id=episode or ident,
        date=pd.Timestamp(now, tz="UTC").strftime("%Y-%m-%d"), symbol=symbol,
        scale=scale, phase=phase, horizon=horizon, t_ns=now,
        release_ns=now + horizon * NS, split=split, known=known,
        excluded_main=excluded, state_index=LABELS[event] if known else -1,
    )


def probabilities(n, event_mass=(.2, .4, .4)):
    p = np.empty(len(STATES))
    for i, mass in enumerate(event_mass):
        p[EVENT_INDEX == i] = mass / np.count_nonzero(EVENT_INDEX == i)
    return np.tile(p, (n, 1))


def receipt_for(receipt, ident):
    return receipt.loc[receipt.origin_id.eq(ident)].iloc[0]


def test_transform_uses_only_fitted_past_and_preserves_missingness():
    train = pd.DataFrame({"a": [1., 3., np.nan], "b": [np.nan, np.inf, -np.inf]})
    transform = Transform().fit(train, ["a", "b"])
    before = {k: np.array(v, copy=True) for k, v in transform.receipt().items() if k != "columns"}
    future = pd.DataFrame({"a": [1e12, np.nan], "b": [999., np.nan]})
    result = transform.transform(future)
    assert result.shape == (2, 4) and np.isfinite(result).all()
    assert result[0, 0] == result[0, 1] == 8
    np.testing.assert_array_equal(result[:, 2:], [[0., 0.], [1., 1.]])
    assert transform.median[0] == 2 and transform.median[1] == 0
    for key, original in before.items():
        np.testing.assert_array_equal(np.asarray(transform.receipt()[key]), original)
    # Prefix transformation cannot depend on what later records accompany it.
    np.testing.assert_array_equal(transform.transform(future.iloc[:1]), result[:1])


def test_cohort_weights_are_fixed_at_issuance():
    frame = pd.DataFrame({
        "date": ["a"] * 5 + ["b"] * 2,
        "episode_id": ["a0"] * 4 + ["a1", "b0", "b1"],
        "origin_id": ["a0_drive", "a0_drive", "a0_counter", "a0_counter", "a1", "b0", "b1"],
    }, index=[2, 4, 6, 8, 10, 12, 14])
    np.testing.assert_array_equal(cohort_weights(frame), np.ones(len(frame)))


def test_later_counter_phase_and_horizon_rows_do_not_reweight_prior_origin():
    first = pd.DataFrame({"date": ["a"], "episode_id": ["a0"], "origin_id": ["a0_drive"]})
    later = pd.DataFrame({"date": ["a", "a", "b"], "episode_id": ["a0", "a0", "b0"],
                          "origin_id": ["a0_counter", "a0_counter", "b0_drive"]})
    initial = cohort_weights(first)
    extended = cohort_weights(pd.concat([first, later], ignore_index=True))
    np.testing.assert_array_equal(extended[:len(first)], initial)


def test_report_score_matches_training_objective_away_from_clip_floor():
    rng = np.random.default_rng(50)
    z = rng.normal(size=(7, len(STATES)))
    p = np.exp(z - z.max(axis=1)[:, None]); p /= p.sum(axis=1, keepdims=True)
    y = np.array([0, 1, 8, 20, 35, 55, 72])
    w = np.array([1., 2., .5, 0., 4., 1., 2.])
    rows = row_scores(p, y)
    assert np.average(rows["structured_loss"], weights=w) == pytest.approx(loss_and_grad(z, y, w)[0])
    assert np.average(rows["joint_nll"], weights=w) == pytest.approx(loss_and_grad(z, y, w, "joint_nll")[0])


def test_adaptation_requires_strict_full_horizon_maturity():
    frame = pd.DataFrame([
        record("source", "2026-06-22 08:00:00"),
        record("exact_release", "2026-06-22 08:05:00"),
        record("one_ns_later", "2026-06-22 08:05:00.000000001"),
    ])
    p = probabilities(len(frame))
    adapted, receipts = adapt(p, frame, CFG)
    assert receipt_for(receipts, "exact_release").history_episodes == 0
    assert not receipt_for(receipts, "exact_release").changed
    assert receipt_for(receipts, "one_ns_later").history_episodes == 1
    assert receipt_for(receipts, "one_ns_later").changed
    assert receipt_for(receipts, "one_ns_later").max_feedback_ns < frame.t_ns.iloc[2]
    np.testing.assert_array_equal(adapted[:2], p[:2])
    assert distribution_marginals(adapted[2])["event"][1] > .4


def test_unmatured_label_and_prediction_changes_leave_earlier_outputs_unchanged():
    frame = pd.DataFrame([
        record("past", "2026-06-22 08:00:00", "DEEP"),
        record("pending", "2026-06-22 08:04:00", "EXTEND"),
        record("query", "2026-06-22 08:06:00", "NONE"),
        record("future", "2026-06-22 09:00:00", "DEEP"),
    ])
    p = probabilities(len(frame))
    expected, _ = adapt(p, frame, CFG)
    changed = frame.copy()
    changed.loc[1:, "state_index"] = LABELS["DEEP"]
    poisoned_predictions = p.copy()
    poisoned_predictions[3] = probabilities(1, (.9, .05, .05))[0]
    actual, _ = adapt(poisoned_predictions, changed, CFG)
    np.testing.assert_array_equal(actual[:3], expected[:3])
    prefix, _ = adapt(p[:3], frame.iloc[:3].copy(), CFG)
    np.testing.assert_array_equal(prefix, expected[:3])


def test_training_unknown_and_excluded_labels_never_supply_feedback():
    frame = pd.DataFrame([
        record("train", "2026-06-22 08:00:00", split="train"),
        record("unknown", "2026-06-22 08:01:00", known=False),
        record("excluded", "2026-06-22 08:02:00", excluded=True),
        record("query", "2026-06-22 09:00:00"),
    ])
    p = probabilities(len(frame))
    adapted, receipts = adapt(p, frame, CFG)
    np.testing.assert_array_equal(adapted, p)
    assert "train" not in receipts.origin_id.to_list()
    assert receipt_for(receipts, "query").history_episodes == 0


def test_current_and_previous_dates_only_with_one_distinct_episode_per_cell():
    frame = pd.DataFrame([
        record("old", "2026-06-22 08:00:00", "DEEP"),
        record("previous", "2026-06-23 08:00:00", "EXTEND"),
        record("current", "2026-06-24 07:00:00", "EXTEND"),
        record("query", "2026-06-24 08:00:00", "NONE"),
    ])
    adapted, receipts = adapt(probabilities(len(frame)), frame, CFG)
    r = receipt_for(receipts, "query")
    assert r.history_episodes == 2 and r.oldest_date == "2026-06-23"
    assert distribution_marginals(adapted[-1])["event"][2] > .4


@pytest.mark.parametrize("second_date,symbol", [
    ("2026-06-23", "GCZ6"), ("2026-06-29", "GCQ6"),
])
def test_contract_change_and_long_calendar_gap_reset_recent_context(second_date, symbol):
    frame = pd.DataFrame([
        record("old", "2026-06-22 08:00:00"),
        record("query", second_date + " 08:00:00", symbol=symbol),
    ])
    p = probabilities(len(frame))
    adapted, receipts = adapt(p, frame, CFG)
    np.testing.assert_array_equal(adapted, p)
    r = receipt_for(receipts, "query")
    assert r.history_episodes == 0 and r.segment == 1


@pytest.mark.parametrize("field,value", [("phase", "COUNTER"), ("scale", "broad"), ("horizon", 900)])
def test_feedback_does_not_cross_scale_phase_or_horizon(field, value):
    kwargs = {field: value}
    frame = pd.DataFrame([
        record("source", "2026-06-22 08:00:00"),
        record("query", "2026-06-22 09:00:00", **kwargs),
    ])
    p = probabilities(len(frame))
    adapted, receipts = adapt(p, frame, CFG)
    np.testing.assert_array_equal(adapted, p)
    assert receipt_for(receipts, "query").history_episodes == 0


def test_duplicate_episode_snapshots_cannot_inflate_supported_cell():
    frame = pd.DataFrame([
        record("first", "2026-06-22 08:00:00", episode="same"),
        record("duplicate", "2026-06-22 08:01:00", episode="same"),
        record("query", "2026-06-22 09:00:00"),
    ])
    with pytest.raises(AssertionError, match="Repeated episode"):
        adapt(probabilities(len(frame)), frame, CFG)


def test_adaptation_preserves_joint_coherence_and_conditional_path_distribution():
    frame = pd.DataFrame([
        record("feedback", "2026-06-22 08:00:00", "EXTEND"),
        record("query", "2026-06-22 09:00:00"),
    ])
    rng = np.random.default_rng(902)
    p = rng.dirichlet(np.full(len(STATES), 2.), size=len(frame))
    adapted, _ = adapt(p, frame, CFG)
    marginal = distribution_marginals(adapted)
    np.testing.assert_allclose(adapted.sum(axis=1), 1)
    assert np.all(adapted >= 0)
    assert np.all(marginal["event"][:, 1] <= 1 - marginal["depth"][:, 0] + 1e-14)
    assert np.all(marginal["event"][:, 2] <= 1 - marginal["extension"][:, 0] + 1e-14)
    # This adapter changes event odds only, not path/time shape inside an event.
    for event in range(3):
        mask = EVENT_INDEX == event
        np.testing.assert_allclose(adapted[1, mask] / adapted[1, mask].sum(),
                                   p[1, mask] / p[1, mask].sum(), atol=1e-14)
