"""Residual adaptation: verified gradient, shrinkage, and conditional capacity."""
import numpy as np
import pytest
from scipy.special import logsumexp

from experiments.adaptive_learning_v1.learner import (
    BASIS_NAMES, SemanticTilt, _tilt_objective, semantic_basis,
)
from experiments.relative_episode_v1.loss import (
    STATES, distribution_marginals, encode_outcome, loss_and_grad,
)


def uniform(n):
    return np.full((n, len(STATES)), 1.0 / len(STATES))


def test_basis_is_frozen_semantic_not_absolute_direction():
    b = semantic_basis()
    assert b.shape == (73, 12) and len(BASIS_NAMES) == 12
    assert set(np.unique(b)) == {0.0, 1.0}
    assert not b[0].any()
    for i, (event, time, depth, extension) in enumerate(STATES[1:], 1):
        assert b[i, :6].sum() == 1
        assert b[i, 6:9].sum() == depth
        assert b[i, 9:].sum() == extension
        assert b[i, time + (0 if event == "DEEP" else 3)] == 1
    b[:] = 99
    assert semantic_basis().max() == 1  # Callers cannot mutate shared semantics.


def test_structured_tilt_gradient_and_penalty_match_finite_differences():
    rng = np.random.default_rng(107)
    p = rng.dirichlet(np.ones(73), 5)
    x = rng.uniform(-1, 1, (5, 3))
    labels = np.array([0, 17, 28, 44, 72])
    weights = np.array([1., 0., .3, 2., .7])
    flat = rng.normal(0, .4, 36)
    args = (np.log(p), x, labels, weights, 7.)
    score, gradient = _tilt_objective(flat, *args)
    eps = 1e-6
    numerical = np.zeros_like(flat)
    for j in range(len(flat)):
        plus = flat.copy(); plus[j] += eps
        minus = flat.copy(); minus[j] -= eps
        numerical[j] = (_tilt_objective(plus, *args)[0] - _tilt_objective(minus, *args)[0]) / (2 * eps)
    np.testing.assert_allclose(gradient, numerical, rtol=2e-5, atol=2e-9)
    logits = np.log(p) + (x @ flat.reshape(3, 12)) @ semantic_basis().T
    data = loss_and_grad(logits, labels, weights)[0]
    assert score == pytest.approx(data + 7 / (2 * weights.sum()) * (flat @ flat))


def conditional_fixture():
    n = 120
    x = np.column_stack([np.ones(n), np.repeat([-1., 1.], n // 2)])
    y = np.repeat([encode_outcome("DEEP", 0, 2, 0),
                   encode_outcome("EXTEND", 2, 0, 3)], n // 2)
    return uniform(n), x, y


def test_conditional_correction_learns_relationship_marginal_cannot():
    p, x, y = conditional_fixture()
    marginal = SemanticTilt().fit(p, x[:, :1], y, prior_mass=2.)
    conditional = SemanticTilt().fit(p, x, y, prior_mass=2.)
    a = marginal.predict_proba(p, x[:, :1])
    b = conditional.predict_proba(p, x)
    np.testing.assert_allclose(a[0], a[-1], atol=1e-12)
    assert b[0, y[0]] > .6 and b[-1, y[-1]] > .6
    events = distribution_marginals(b)["event"]
    assert events[0, 1] > .9 and events[-1, 2] > .9
    assert loss_and_grad(np.log(b), y)[0] + .3 < loss_and_grad(np.log(a), y)[0]
    for model in (marginal, conditional):
        r = model.fit_receipt_
        assert r["converged"] and r["max_abs_gradient"] < 3e-6
        assert r["final_objective"] == pytest.approx(r["final_data_loss"] + r["penalty"])


def test_stronger_history_mass_reduces_shrinkage_and_receipt_has_ess():
    p, x, y = conditional_fixture()
    weights = np.tile([0., 1., 2.], 40)
    weak = SemanticTilt().fit(p, x, y, weights, prior_mass=80.)
    strong = SemanticTilt().fit(p, x, y, weights * 4, prior_mass=80.)
    assert strong.fit_receipt_["ridge_coefficient"] == weak.fit_receipt_["ridge_coefficient"] / 4
    assert strong.fit_receipt_["theta_l2_norm"] > weak.fit_receipt_["theta_l2_norm"]
    assert weak.fit_receipt_["effective_sample_size"] == pytest.approx(weights.sum() ** 2 / (weights @ weights))
    assert strong.fit_receipt_["effective_sample_size"] == weak.fit_receipt_["effective_sample_size"]
    assert weak.fit_receipt_["positive_weight_rows"] == 80


def test_fit_is_deterministic_restarts_zero_and_does_not_mutate_inputs():
    p, x, y = conditional_fixture()
    saved = [a.copy() for a in (p, x, y)]
    model = SemanticTilt().fit(p, x, y)
    expected = model.theta_.copy()
    model.theta_[:] = 1234  # Previous state may never be a hidden warm start.
    model.fit(p, x, y)
    np.testing.assert_array_equal(model.theta_, expected)
    for original, current in zip(saved, (p, x, y)):
        np.testing.assert_array_equal(original, current)
    probabilities = model.predict(p, x)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=2e-15)
    assert np.isfinite(probabilities).all() and (probabilities > 0).all()
    distribution_marginals(probabilities)


def test_zero_feature_has_exact_frozen_fallback_without_implicit_intercept():
    rng = np.random.default_rng(410)
    p = rng.dirichlet(np.ones(73), 5)
    x = np.zeros((5, 1)); y = np.array([0, 10, 20, 30, 40])
    model = SemanticTilt().fit(p, x, y)
    np.testing.assert_array_equal(model.theta_, np.zeros((1, 12)))
    np.testing.assert_allclose(model.predict_proba(p, x), p, atol=5e-17, rtol=1e-14)
    assert model.fit_receipt_["iterations"] == 0


def test_event_time_tilt_preserves_group_conditionals_but_scale_tilt_changes_them():
    rng = np.random.default_rng(428)
    p = rng.dirichlet(np.ones(73))
    b = semantic_basis()
    theta = np.zeros(12); theta[:6] = [-1, 1, .5, -.7, .2, .3]
    z = np.log(p) + b @ theta
    q = np.exp(z - logsumexp(z))
    group = b[:, 0] == 1
    np.testing.assert_allclose(q[group] / q[group].sum(), p[group] / p[group].sum())
    theta[7] = 1.2  # A depth exceedance can revise the within-group shape.
    z = np.log(p) + b @ theta
    q2 = np.exp(z - logsumexp(z))
    assert not np.allclose(q2[group] / q2[group].sum(), p[group] / p[group].sum())


@pytest.mark.parametrize("bad_y", [np.array([-1, 2]), np.array([73, 2]), np.array([1., 2.]), np.array([[1, 2]])])
def test_rejects_unknown_or_noninteger_labels(bad_y):
    with pytest.raises(ValueError):
        SemanticTilt().fit(uniform(2), np.ones((2, 1)), bad_y)


@pytest.mark.parametrize("bad_weights", [[0., 0.], [-1., 2.], [np.nan, 1.], [np.inf, 1.], [1.]])
def test_rejects_bad_weight_arrays(bad_weights):
    with pytest.raises(ValueError):
        SemanticTilt().fit(uniform(2), np.ones((2, 1)), np.array([0, 1]), bad_weights)


@pytest.mark.parametrize("bad_prior", ["zero", "negative", "nan", "not_normalized"])
def test_rejects_invalid_prior_without_clipping(bad_prior):
    p = uniform(2)
    if bad_prior == "zero": p[0, 0] = 0
    if bad_prior == "negative": p[0, 0] = -.1
    if bad_prior == "nan": p[0, 0] = np.nan
    if bad_prior == "not_normalized": p *= 1.1
    with pytest.raises(ValueError):
        SemanticTilt().fit(p, np.ones((2, 1)), np.array([0, 1]))


@pytest.mark.parametrize("bad_x", [np.ones((2, 0)), np.ones((2, 33)), np.ones((2, 1)) * 1.1,
                                    np.array([[0.], [np.nan]]), np.ones((1, 1))])
def test_requires_bounded_low_dimensional_features(bad_x):
    with pytest.raises(ValueError):
        SemanticTilt().fit(uniform(2), bad_x, np.array([0, 1]))


@pytest.mark.parametrize("prior_mass", [0., -1., np.nan, np.inf])
def test_requires_finite_positive_pull_to_prior(prior_mass):
    with pytest.raises(ValueError):
        SemanticTilt().fit(uniform(2), np.ones((2, 1)), np.array([0, 1]), prior_mass=prior_mass)


def test_empty_history_and_unfitted_prediction_are_explicit():
    with pytest.raises(ValueError, match="empty history"):
        SemanticTilt().fit(uniform(0), np.ones((0, 1)), np.array([], dtype=int))
    with pytest.raises(RuntimeError, match="fit must"):
        SemanticTilt().predict_proba(uniform(2), np.ones((2, 1)))
