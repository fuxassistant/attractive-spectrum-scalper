"""Finite optima and verified derivatives for explicit intercept regularization."""
import numpy as np
import pytest
from scipy import sparse

from experiments.relative_episode_v1.loss import STATES, encode_outcome, loss_and_grad
from experiments.relative_episode_v1.model import LinearDistribution, _linear_objective


@pytest.mark.parametrize("mode", ["structured", "joint_nll"])
def test_penalized_objective_analytic_gradient(mode):
    rng = np.random.default_rng(635)
    x = rng.normal(size=(4, 2))
    y = np.array([0, 15, 46, 72])
    weight = np.array([1., 0., 2., .5])
    parameters = rng.normal(size=(3, len(STATES))).ravel()
    prior = rng.normal(size=len(STATES)); prior -= prior.mean()
    arguments = (x, y, weight, mode, .01, prior, 1e-4)
    score, gradient = _linear_objective(parameters, *arguments)
    numerical = np.zeros_like(parameters)
    eps = 1e-6
    for j in range(len(parameters)):
        plus = parameters.copy(); plus[j] += eps
        minus = parameters.copy(); minus[j] -= eps
        numerical[j] = (_linear_objective(plus, *arguments)[0]
                        - _linear_objective(minus, *arguments)[0]) / (2 * eps)
    np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=3e-9)
    theta = parameters.reshape(3, len(STATES))
    data_score = loss_and_grad(x @ theta[:2] + theta[2], y, weight, mode)[0]
    expected_penalty = .005 * np.sum(theta[:2] ** 2) + .00005 * np.sum((theta[2] - prior) ** 2)
    assert score == pytest.approx(data_score + expected_penalty)


@pytest.mark.parametrize("mode", ["structured", "joint_nll"])
def test_many_unseen_states_have_finite_converged_optimum(mode):
    x = np.repeat([[-1., .5], [1., -.5]], 40, axis=0)
    y = np.repeat([encode_outcome("DEEP", 0, 2, 0),
                   encode_outcome("EXTEND", 2, 0, 3)], 40)
    model = LinearDistribution().fit(x, y, mode=mode, max_iter=250)
    r = model.fit_receipt_
    assert r["converged"] and r["iterations"] < 250
    assert r["unseen_states"] == 71 and r["prior_states"] == 73
    assert r["intercept_prior_l2"] == 1e-4
    assert r["max_abs_gradient"] < 2e-6
    assert r["final_objective"] == pytest.approx(r["final_data_loss"] + r["coefficient_penalty"] + r["intercept_penalty"])
    assert np.isfinite(model.intercept_).all()
    np.testing.assert_allclose(model.intercept_prior_.sum(), 0, atol=1e-12)
    p = model.predict_proba(x)
    assert np.all(p > 0)
    assert p[0, y[0]] > .9 and p[-1, y[-1]] > .9
    # The same X interface is inherited; no new preprocessing is hidden here.
    np.testing.assert_allclose(model.predict_proba(sparse.csr_matrix(x)), p)


def test_intercept_only_absent_classes_converge_and_have_stationary_derivative():
    x = np.empty((30, 0))
    y = np.repeat([0, 12, 54], [6, 15, 9])
    model = LinearDistribution().fit(x, y, max_iter=250)
    assert model.fit_receipt_["converged"]
    _, gradient = _linear_objective(model.intercept_.copy(), x, y, np.ones(30),
                                    "structured", .01, model.intercept_prior_, 1e-4)
    assert np.max(np.abs(gradient)) < 2e-6
    base = model.fit_receipt_["final_objective"]
    # Driving an unseen intercept towards -infinity now increases the penalty.
    changed = model.intercept_.copy(); changed[72] -= 100
    assert _linear_objective(changed, x, y, np.ones(30), "structured", .01,
                             model.intercept_prior_, 1e-4)[0] > base


def test_same_training_prior_for_both_losses_and_weight_unit_invariance():
    x = np.zeros((6, 1)); y = np.array([0, 0, 1, 1, 1, 72])
    weight = np.array([1., 2., 1., 3., 2., 1.])
    structured = LinearDistribution().fit(x, y, weight, max_iter=250)
    joint = LinearDistribution().fit(x, y, weight * 17, mode="joint_nll", max_iter=250)
    np.testing.assert_allclose(structured.initial_prior_, joint.initial_prior_)
    np.testing.assert_allclose(structured.intercept_prior_, joint.intercept_prior_)
    assert structured.fit_receipt_["intercept_prior_l2"] == joint.fit_receipt_["intercept_prior_l2"]


@pytest.mark.parametrize("bad", [0., -1., np.inf, np.nan])
def test_intercept_penalty_must_be_positive_finite(bad):
    with pytest.raises(ValueError, match="intercept_prior_l2"):
        LinearDistribution().fit(np.zeros((1, 1)), np.array([0]), intercept_prior_l2=bad)
