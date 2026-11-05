"""Finite linear-distribution fits, with an explicitly regularized intercept.

The proper data score in loss.py is unchanged. A small quadratic pull toward
the centered log smoothed *training* frequencies gives unseen-state intercepts
a finite optimum. Both compared objectives use the same penalty and prior.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .loss import (
    STATES, LinearDistribution as _PredictionInterface,
    _features, _labels_and_weights, loss_and_grad,
)


def _linear_objective(flat, X, y, weights, mode, l2, intercept_prior, intercept_prior_l2):
    """Penalized objective and analytic derivative in flattened matrix order."""
    d = X.shape[1]
    theta = np.asarray(flat).reshape(d + 1, len(STATES))
    score, dz = loss_and_grad(X @ theta[:d] + theta[d], y, weights, mode)
    intercept_difference = theta[d] - intercept_prior
    penalty = (0.5 * l2 * np.sum(theta[:d] ** 2)
               + 0.5 * intercept_prior_l2 * np.sum(intercept_difference ** 2))
    derivative = np.empty_like(theta)
    derivative[:d] = np.asarray(X.T @ dz) + l2 * theta[:d]
    derivative[d] = dz.sum(axis=0) + intercept_prior_l2 * intercept_difference
    return score + penalty, derivative.ravel()


class LinearDistribution(_PredictionInterface):
    """Linear feasible-state probabilities with coefficient and intercept priors.

    Features are preprocessed by the caller; an intercept is added internally.
    ``intercept_prior_l2`` is regularization, not a modification of the proper
    probability score. The default is fixed for structured and joint-NLL fits.
    """

    def fit(self, X, y, sample_weight=None, mode="structured", max_iter=100,
            l2=0.01, intercept_prior_l2=1e-4):
        x = _features(X)
        n, d = x.shape
        if n == 0:
            raise ValueError("cannot fit an empty dataset")
        y, w = _labels_and_weights(y, sample_weight, n)
        if mode not in ("structured", "joint_nll"):
            raise ValueError("mode must be structured or joint_nll")
        if not np.isfinite(l2) or l2 < 0 or int(max_iter) != max_iter or max_iter < 1:
            raise ValueError("l2 must be finite/nonnegative and max_iter a positive integer")
        if not np.isfinite(intercept_prior_l2) or intercept_prior_l2 <= 0:
            raise ValueError("intercept_prior_l2 must be finite and positive")
        k = len(STATES)
        counts = np.bincount(y, weights=w * n, minlength=k)
        prior = (counts + 1.0 / k) / (n + 1.0)
        intercept_prior = np.log(prior)
        intercept_prior -= intercept_prior.mean()
        parameters = np.zeros((d + 1, k), dtype=float)
        parameters[d] = intercept_prior

        def objective(flat):
            return _linear_objective(flat, x, y, w, mode, l2,
                                     intercept_prior, intercept_prior_l2)

        initial_objective = float(objective(parameters.ravel())[0])
        result = minimize(
            objective, parameters.ravel(), jac=True, method="L-BFGS-B",
            options={"maxiter": int(max_iter), "ftol": 1e-10, "gtol": 1e-6,
                     "maxls": 40, "maxcor": 30},
        )
        fitted = result.x.reshape(d + 1, k)
        self.coef_ = fitted[:d].copy()
        self.intercept_ = fitted[d].copy()
        self.n_features_in_ = d
        self.classes_ = np.arange(k)
        self.initial_prior_ = prior
        self.intercept_prior_ = intercept_prior
        score = loss_and_grad(x @ self.coef_ + self.intercept_, y, w, mode)[0]
        coefficient_penalty = 0.5 * l2 * np.sum(self.coef_ ** 2)
        intercept_penalty = 0.5 * intercept_prior_l2 * np.sum((self.intercept_ - intercept_prior) ** 2)
        self.fit_receipt_ = dict(
            mode=mode, n_rows=n, n_features=d, n_states=k, l2=float(l2),
            intercept_prior_l2=float(intercept_prior_l2),
            intercept_prior="CENTERED_LOG_SMOOTHED_TRAINING_FREQUENCY",
            prior_total_pseudo_observations=1.0, prior_states=k,
            max_iter=int(max_iter), converged=bool(result.success),
            status=int(result.status), message=str(result.message),
            iterations=int(result.nit), evaluations=int(result.nfev),
            initial_objective=initial_objective, final_objective=float(result.fun),
            final_data_loss=float(score), coefficient_penalty=float(coefficient_penalty),
            intercept_penalty=float(intercept_penalty),
            max_abs_gradient=float(np.max(np.abs(result.jac))),
            observed_states=int(np.count_nonzero(counts)),
            unseen_states=int(np.count_nonzero(counts == 0)),
        )
        return self
