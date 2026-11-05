"""Semantic coherence, probability scoring, and analytic-gradient checks."""
import numpy as np
import pytest
from scipy import sparse
from scipy.special import softmax

from experiments.relative_episode_v1.loss import (
    STATES, EVENTS, EVENT_TIME_STATES, LinearDistribution,
    distribution_marginals, encode_outcome, loss_and_grad,
)


def test_catalog_contains_only_feasible_joint_outcomes():
    assert len(STATES) == len(set(STATES)) == 73
    assert STATES[0] == ("NONE", -1, 0, 0)
    for i, state in enumerate(STATES):
        assert encode_outcome(*state) == i
        event, time, depth, extension = state
        if event == "DEEP":
            assert depth >= 1 and time in (0, 1, 2)
        if event == "EXTEND":
            assert extension >= 1 and time in (0, 1, 2)
    for impossible in [("NONE", 0, 0, 0), ("NONE", -1, 1, 0),
                       ("DEEP", 0, 0, 2), ("EXTEND", 0, 2, 0),
                       ("UNKNOWN", -1, 0, 0)]:
        with pytest.raises(ValueError, match="infeasible"):
            encode_outcome(*impossible)


def test_marginals_preserve_probability_and_event_scale_implications():
    rng = np.random.default_rng(1204)
    p = rng.dirichlet(np.ones(len(STATES)), size=9)
    m = distribution_marginals(p)
    for key in ("event", "event_time", "depth", "extension"):
        np.testing.assert_allclose(m[key].sum(axis=1), 1.0)
    np.testing.assert_allclose(m["event"][:, 0], p[:, 0])
    for event in EVENTS:
        ids = [i for i, state in enumerate(EVENT_TIME_STATES) if state[0] == event]
        np.testing.assert_allclose(m["event"][:, EVENTS.index(event)], m["event_time"][:, ids].sum(axis=1))
    assert np.all(m["event"][:, 1] <= 1 - m["depth"][:, 0] + 1e-14)
    assert np.all(m["event"][:, 2] <= 1 - m["extension"][:, 0] + 1e-14)
    for key in ("depth_cdf", "extension_cdf"):
        assert np.all(np.diff(m[key], axis=1) >= -1e-14)
    for key in m:
        np.testing.assert_allclose(distribution_marginals(p[0])[key], m[key][0])


@pytest.mark.parametrize("mode", ["structured", "joint_nll"])
def test_analytic_gradient_matches_central_differences_with_row_weights(mode):
    rng = np.random.default_rng(4207)
    z = rng.normal(size=(3, len(STATES)))
    y = np.array([0, 23, 71])
    weight = np.array([0.25, 0.0, 2.0])
    value, gradient = loss_and_grad(z, y, weight, mode)
    numerical = np.zeros_like(z)
    eps = 1e-6
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            plus = z.copy(); plus[i, j] += eps
            minus = z.copy(); minus[i, j] -= eps
            numerical[i, j] = (loss_and_grad(plus, y, weight, mode)[0]
                               - loss_and_grad(minus, y, weight, mode)[0]) / (2 * eps)
    np.testing.assert_allclose(gradient, numerical, atol=2e-9, rtol=2e-6)
    np.testing.assert_allclose(gradient.sum(axis=1), 0, atol=1e-14)
    np.testing.assert_array_equal(gradient[1], np.zeros(len(STATES)))
    assert value == pytest.approx(loss_and_grad(z + 100, y, weight * 7, mode)[0])


@pytest.mark.parametrize("mode", ["structured", "joint_nll"])
def test_true_distribution_minimizes_expected_score(mode):
    rng = np.random.default_rng(7821)
    truth = rng.dirichlet(np.full(len(STATES), 2.0))
    labels = np.arange(len(STATES))
    truth_logits = np.broadcast_to(np.log(truth), (len(STATES), len(STATES)))
    best, grad = loss_and_grad(truth_logits, labels, truth, mode)
    # All rows share one forecast: its expected derivative vanishes at truth.
    np.testing.assert_allclose(grad.sum(axis=0), 0.0, atol=2e-16)
    for _ in range(12):
        alternative = rng.dirichlet(np.full(len(STATES), 2.0))
        loss, _ = loss_and_grad(np.broadcast_to(np.log(alternative), truth_logits.shape), labels, truth, mode)
        assert loss > best


def test_path_order_matters_even_when_depth_extension_and_time_match():
    deep = encode_outcome("DEEP", 1, 2, 2)
    extend = encode_outcome("EXTEND", 1, 2, 2)
    p = np.full(len(STATES), 0.01 / (len(STATES) - 1))
    p[deep] = 0.99
    logits = np.log(p)[None]
    right = loss_and_grad(logits, np.array([deep]))[0]
    wrong_order = loss_and_grad(logits, np.array([extend]))[0]
    assert wrong_order > right + 5
    a = distribution_marginals(np.eye(len(STATES))[deep])
    b = distribution_marginals(np.eye(len(STATES))[extend])
    np.testing.assert_array_equal(a["depth"], b["depth"])
    np.testing.assert_array_equal(a["extension"], b["extension"])
    assert not np.array_equal(a["event"], b["event"])


def test_ordinal_component_penalizes_farther_scale_error_more():
    actual = encode_outcome("DEEP", 1, 1, 0)
    near = encode_outcome("DEEP", 1, 2, 0)
    far = encode_outcome("DEEP", 1, 3, 0)
    z = np.full((2, len(STATES)), -5.0)
    z[0, near] = z[1, far] = 3.0
    # Both predictions have the same joint and event/time likelihood for y.
    near_loss = loss_and_grad(z[:1], np.array([actual]))[0]
    far_loss = loss_and_grad(z[1:], np.array([actual]))[0]
    assert far_loss > near_loss


def test_large_logit_ranges_remain_finite_without_clipping_probabilities():
    z = np.full((2, len(STATES)), -10000.0)
    z[:, 0] = 10000.0
    loss, grad = loss_and_grad(z, np.array([0, 72]))
    assert np.isfinite(loss) and np.isfinite(grad).all()
    assert loss > 10000


@pytest.mark.parametrize("mode", ["structured", "joint_nll"])
def test_linear_model_learns_feature_dependent_outcomes_and_exposes_receipt(mode):
    x = np.repeat(np.array([[-1.0], [1.0]]), 30, axis=0)
    deep = encode_outcome("DEEP", 0, 2, 0)
    extend = encode_outcome("EXTEND", 2, 0, 3)
    y = np.repeat([deep, extend], 30)
    model = LinearDistribution().fit(x, y, mode=mode, max_iter=150, l2=0.01)
    prediction = model.predict_proba(np.array([[-1.0], [1.0]]))
    assert prediction[0, deep] > 0.9 and prediction[1, extend] > 0.9
    receipt = model.fit_receipt_
    assert receipt["converged"] and receipt["iterations"] > 0
    assert receipt["final_objective"] < receipt["initial_objective"]
    assert receipt["observed_states"] == 2
    assert np.isfinite(model.intercept_).all() and np.all(model.initial_prior_ > 0)
    np.testing.assert_allclose(model.predict_proba(sparse.csr_matrix(x)), model.predict_proba(x))


def test_sparse_fit_and_intercept_only_fit_are_supported():
    y = np.array([0, 0, 1, 1, 1, 1], dtype=int)
    x = np.arange(12).reshape(6, 2) / 12
    dense = LinearDistribution().fit(x, y, max_iter=150)
    compressed = LinearDistribution().fit(sparse.csr_matrix(x), y, max_iter=150)
    np.testing.assert_allclose(dense.predict_proba(x), compressed.predict_proba(x), atol=1e-7)
    intercept = LinearDistribution().fit(np.zeros((6, 0)), y, max_iter=150)
    p = intercept.predict_proba(np.zeros((2, 0)))
    np.testing.assert_allclose(p[0], p[1])
    assert p[0, 1] > p[0, 0] > p[0, 2]


def test_input_contract_rejects_missing_labels_bad_weights_and_bad_features():
    z = np.zeros((1, len(STATES)))
    for y in [np.array([-1]), np.array([73]), np.array([1.5])]:
        with pytest.raises(ValueError):
            loss_and_grad(z, y)
    for w in [[0], [-1], [np.nan], [np.inf]]:
        with pytest.raises(ValueError):
            loss_and_grad(z, np.array([0]), w)
    with pytest.raises(ValueError, match="finite"):
        LinearDistribution().fit(np.array([[np.nan]]), np.array([0]))
    with pytest.raises(ValueError, match="sum to one"):
        distribution_marginals(np.ones(len(STATES)))
    with pytest.raises(RuntimeError, match="fit"):
        LinearDistribution().predict_proba(np.zeros((1, 1)))
