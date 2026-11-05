"""Small, coherent corrections to a frozen 73-state path forecast.

The caller owns causal history selection and bounded feature construction. Each
fit starts at zero: history outside the supplied rows cannot survive in a warm
start. The correction uses 12 fixed semantic directions, rather than fitting
73 unrestricted logits per feature. Nothing here selects a trading action.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from experiments.relative_episode_v1.loss import STATES, loss_and_grad


MAX_FEATURES = 32
FEATURE_BOUND = 1.0
BASIS_NAMES = tuple(
    [f"{event.lower()}_time_{time}" for event in ("DEEP", "EXTEND") for time in range(3)]
    + [f"depth_ge_{threshold}" for threshold in range(1, 4)]
    + [f"extension_ge_{threshold}" for threshold in range(1, 4)]
)


def semantic_basis():
    """Return a new (73, 12) matrix of unscaled binary semantic indicators.

    NONE is the reference event/time group. The remaining columns represent
    ordinal exceedance of depth/extension bins, not absolute price direction.
    Their fixed scale gives the quadratic penalty an explicit interpretation.
    """
    return np.asarray([
        [float(event == selected and time == t)
         for selected in ("DEEP", "EXTEND") for t in range(3)]
        + [float(depth >= threshold) for threshold in range(1, 4)]
        + [float(extension >= threshold) for threshold in range(1, 4)]
        for event, time, depth, extension in STATES
    ])


def _inputs(prior, X, *, fitting):
    p = np.asarray(prior, dtype=float)
    x = np.asarray(X, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(STATES):
        raise ValueError(f"prior must have shape (rows, {len(STATES)})")
    if not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("prior must be finite and strictly positive; zeros are not clipped")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-10, rtol=1e-10):
        raise ValueError("prior rows must sum to one; no implicit renormalization")
    if x.ndim != 2 or len(x) != len(p) or not 1 <= x.shape[1] <= MAX_FEATURES:
        raise ValueError(f"X must match prior rows and contain 1 to {MAX_FEATURES} columns")
    if not np.isfinite(x).all() or np.any(np.abs(x) > FEATURE_BOUND + 1e-12):
        raise ValueError(f"X must be finite and bounded by +/-{FEATURE_BOUND}")
    if fitting and len(p) == 0:
        raise ValueError("empty history must fall back to the frozen forecast in the caller")
    return p, x


def _labels_weights(y, sample_weight, n):
    labels = np.asarray(y)
    if labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("y must contain one integer state index per row")
    if np.any((labels < 0) | (labels >= len(STATES))):
        raise ValueError("y must contain only known feasible state indices")
    weights = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if weights.shape != (n,) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("sample_weight must be finite, nonnegative, and match rows")
    total = float(weights.sum())
    square_total = float(weights @ weights)
    if not np.isfinite(total) or total <= 0 or not np.isfinite(square_total) or square_total <= 0:
        raise ValueError("sample_weight must have finite positive total and squared total")
    return labels.astype(np.int64, copy=False), weights, total


def _tilt_objective(flat, log_prior, X, y, weights, prior_mass, basis=None):
    """Penalized weighted score and exact derivative for validated arrays.

    Weight units matter: doubling effective history weight halves the pull to
    the frozen prior. This is (sum(w * score) + prior_mass/2 * ||theta||^2)
    divided by sum(w), rather than normalizing history before setting ridge.
    """
    b = semantic_basis() if basis is None else basis
    theta = np.asarray(flat).reshape(X.shape[1], b.shape[1])
    logits = log_prior + (X @ theta) @ b.T
    score, dz = loss_and_grad(logits, y, weights, mode="structured")
    ridge = float(prior_mass) / float(np.sum(weights))
    penalty = 0.5 * ridge * float(np.sum(theta * theta))
    derivative = (X.T @ dz) @ b + ridge * theta
    return float(score + penalty), derivative.ravel()


class SemanticTilt:
    """Fit a bounded-input residual distribution around supplied frozen priors.

    No intercept is added: include a column of ones when a marginal correction
    is intended. Feature preprocessing, strict feedback maturity, admissible
    history, and insufficient-support fallback all belong to the runner.
    """

    def fit(self, prior, X, y, sample_weight=None, prior_mass=80.0, max_iter=150):
        p, x = _inputs(prior, X, fitting=True)
        labels, weights, total = _labels_weights(y, sample_weight, len(p))
        if not np.isfinite(prior_mass) or prior_mass <= 0:
            raise ValueError("prior_mass must be finite and positive")
        if isinstance(max_iter, bool) or not np.isfinite(max_iter) or int(max_iter) != max_iter or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        basis = semantic_basis()
        log_prior = np.log(p)  # Strictly positive input; no probability floor.
        initial = np.zeros((x.shape[1], basis.shape[1]), dtype=float)

        def objective(flat):
            return _tilt_objective(flat, log_prior, x, labels, weights, prior_mass, basis)

        initial_score = objective(initial.ravel())[0]
        result = minimize(
            objective, initial.ravel(), jac=True, method="L-BFGS-B",
            options={"maxiter": int(max_iter), "ftol": 1e-10, "gtol": 1e-6,
                     "maxls": 30, "maxcor": 15},
        )
        if not np.isfinite(result.x).all() or not np.isfinite(result.fun) or not np.isfinite(result.jac).all():
            raise FloatingPointError("non-finite residual fit; caller must retain frozen forecast")
        self.theta_ = result.x.reshape(initial.shape).copy()
        self.basis_ = basis
        self.n_features_in_ = x.shape[1]
        final_data_loss = loss_and_grad(
            log_prior + (x @ self.theta_) @ basis.T, labels, weights,
        )[0]
        penalty = 0.5 * float(prior_mass) / total * float(np.sum(self.theta_ ** 2))
        self.fit_receipt_ = {
            "mode": "structured_semantic_tilt", "n_rows": len(p),
            "positive_weight_rows": int(np.count_nonzero(weights)),
            "n_features": x.shape[1], "n_basis": basis.shape[1], "n_states": len(STATES),
            "sum_weights": total, "effective_sample_size": total * total / float(weights @ weights),
            "prior_mass": float(prior_mass), "ridge_coefficient": float(prior_mass) / total,
            "initialization": "ZERO_EVERY_FIT", "feature_bound": FEATURE_BOUND,
            "basis_names": list(BASIS_NAMES), "max_iter": int(max_iter),
            "converged": bool(result.success), "status": int(result.status),
            "message": str(result.message), "iterations": int(result.nit),
            "evaluations": int(result.nfev), "initial_objective": float(initial_score),
            "final_objective": float(result.fun), "final_data_loss": float(final_data_loss),
            "penalty": penalty, "max_abs_gradient": float(np.max(np.abs(result.jac))),
            "theta_l2_norm": float(np.linalg.norm(self.theta_)),
        }
        return self

    def predict_proba(self, prior, X):
        if not hasattr(self, "theta_"):
            raise RuntimeError("fit must be called before predict_proba")
        p, x = _inputs(prior, X, fitting=False)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("feature count differs from fit")
        logits = np.log(p) + (x @ self.theta_) @ self.basis_.T
        if not np.isfinite(logits).all():
            raise FloatingPointError("non-finite corrected logits")
        return np.exp(logits - logsumexp(logits, axis=1)[:, None])

    def predict(self, prior, X):
        """Alias returning the full probability distribution, never a state argmax."""
        return self.predict_proba(prior, X)
