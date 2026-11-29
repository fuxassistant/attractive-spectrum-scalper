"""Coherent finite path distributions and an outcome-independent proper score.

Every state describes one *future* after frozen episode coordinates.  The depth
and extension bins use edges (0.25, 0.75, 1.5); a value exactly on an edge belongs
to the upper bin.  Event-time bins are supplied by the target builder.  NONE
means fully observed through the horizon with neither first barrier reached.
Missing/censored paths are not NONE and must not be passed as ordinary targets.

The structured score is 0.25 joint NLL + event/time NLL + 0.5 depth ordinal
Brier + 0.5 extension ordinal Brier.  Each ordinal score averages the three
cumulative-bin errors.  Its strictly positive joint-log component identifies
the full finite distribution; all other terms are proper marginal scores.
No class-dependent weights, focal weighting, or equity enter this objective.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp


BIN_EDGES = (0.25, 0.75, 1.5)
EVENTS = ("NONE", "DEEP", "EXTEND")
EVENT_TIME_STATES = [("NONE", -1)] + [
    (event, time_bin) for event in EVENTS[1:] for time_bin in range(3)
]
STATES = [("NONE", -1, 0, 0)] + [
    (event, time_bin, depth_bin, extension_bin)
    for event in EVENTS[1:]
    for time_bin in range(3)
    for depth_bin in range(4)
    for extension_bin in range(4)
    if (event == "DEEP" and depth_bin >= 1)
    or (event == "EXTEND" and extension_bin >= 1)
]
_STATE_INDEX = {state: index for index, state in enumerate(STATES)}
_EVENT_INDEX = np.array([EVENTS.index(state[0]) for state in STATES])
_EVENT_TIME_INDEX = np.array([EVENT_TIME_STATES.index(state[:2]) for state in STATES])
_DEPTH_INDEX = np.array([state[2] for state in STATES])
_EXTENSION_INDEX = np.array([state[3] for state in STATES])
_EVENT_MATRIX = np.eye(len(EVENTS))[_EVENT_INDEX]
_EVENT_TIME_MATRIX = np.eye(len(EVENT_TIME_STATES))[_EVENT_TIME_INDEX]
_DEPTH_MATRIX = np.eye(4)[_DEPTH_INDEX]
_EXTENSION_MATRIX = np.eye(4)[_EXTENSION_INDEX]
_DEPTH_CDF_MATRIX = (_DEPTH_INDEX[:, None] <= np.arange(3)).astype(float)
_EXTENSION_CDF_MATRIX = (_EXTENSION_INDEX[:, None] <= np.arange(3)).astype(float)


def encode_outcome(event, time_bin, depth_bin, extension_bin):
    """Return the state index, rejecting structurally impossible outcomes."""
    state = (event, time_bin, depth_bin, extension_bin)
    try:
        return _STATE_INDEX[state]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"infeasible relative-episode outcome: {state!r}") from exc


def distribution_marginals(probabilities):
    """Project (..., 73) probabilities to coherent event/time and scale marginals.

    Returned keys: event (3), event_time (7), depth (4), extension (4),
    depth_cdf (3), extension_cdf (3).  Group ordering is specified by EVENTS,
    EVENT_TIME_STATES, and the ascending bin indices.
    """
    p = np.asarray(probabilities, dtype=float)
    if p.ndim < 1 or p.shape[-1] != len(STATES):
        raise ValueError(f"probabilities must have last dimension {len(STATES)}")
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    if not np.allclose(p.sum(axis=-1), 1.0, atol=1e-8, rtol=1e-8):
        raise ValueError("probabilities must sum to one")
    return dict(
        event=p @ _EVENT_MATRIX,
        event_time=p @ _EVENT_TIME_MATRIX,
        depth=p @ _DEPTH_MATRIX,
        extension=p @ _EXTENSION_MATRIX,
        depth_cdf=p @ _DEPTH_CDF_MATRIX,
        extension_cdf=p @ _EXTENSION_CDF_MATRIX,
    )


def _labels_and_weights(state_indices, sample_weight, n):
    raw = np.asarray(state_indices)
    if raw.shape != (n,) or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("state_indices must be a one-dimensional integer array matching rows")
    y = raw.astype(np.int64, copy=False)
    if np.any((y < 0) | (y >= len(STATES))):
        raise ValueError("state index outside the feasible catalog")
    w = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("sample weights must be finite, nonnegative, and match rows")
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("sample weights must have positive finite total")
    return y, w / total


def loss_and_grad(logits, state_indices, sample_weight=None, mode="structured"):
    """Return weighted mean score and its analytic gradient w.r.t. logits.

    ``logits`` has shape (observations, 73); the gradient has the same shape.
    Row weights are normalized to sum to one.  Their interpretation is a
    sampling/cohort choice; outcome-based weighting changes the estimand.
    """
    z = np.asarray(logits, dtype=float)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] != len(STATES):
        raise ValueError(f"logits must have shape (positive rows, {len(STATES)})")
    if not np.isfinite(z).all():
        raise ValueError("logits must be finite")
    if mode not in ("structured", "joint_nll"):
        raise ValueError("mode must be structured or joint_nll")
    n = len(z)
    y, w = _labels_and_weights(state_indices, sample_weight, n)
    rows = np.arange(n)
    log_normalizer = logsumexp(z, axis=1)
    p = np.exp(z - log_normalizer[:, None])
    joint_nll = log_normalizer - z[rows, y]
    grad = p.copy()
    grad[rows, y] -= 1.0
    if mode == "joint_nll":
        return float(w @ joint_nll), grad * w[:, None]

    score = 0.25 * joint_nll
    grad *= 0.25
    # Conditional softmax over the observed event/time group avoids dividing
    # by a potentially underflowed marginal probability.
    group_mask = _EVENT_TIME_INDEX[None, :] == _EVENT_TIME_INDEX[y, None]
    group_logits = np.where(group_mask, z, -np.inf)
    group_normalizer = logsumexp(group_logits, axis=1)
    score += log_normalizer - group_normalizer
    conditional = np.exp(group_logits - group_normalizer[:, None])
    grad += p - conditional
    for matrix in (_DEPTH_CDF_MATRIX, _EXTENSION_CDF_MATRIX):
        error = p @ matrix - matrix[y]
        score += 0.5 * np.mean(error * error, axis=1)
        # d(0.5 * mean(error**2))/dp, followed by the softmax Jacobian.
        probability_grad = (error @ matrix.T) / matrix.shape[1]
        grad += p * (probability_grad - np.sum(p * probability_grad, axis=1)[:, None])
    return float(w @ score), grad * w[:, None]


def _features(X):
    if sparse.issparse(X):
        x = X.tocsr().astype(float, copy=False)
        finite = np.isfinite(x.data).all()
    else:
        x = np.asarray(X, dtype=float)
        finite = np.isfinite(x).all()
    if x.ndim != 2 or not finite:
        raise ValueError("X must be a finite two-dimensional preprocessed feature matrix")
    return x


class LinearDistribution:
    """Regularized linear logits over feasible path states.

    Input features must already be imputed/scaled using admissible past data.
    This class adds an intercept automatically, and applies 0.5*l2*||coef||^2
    only to feature coefficients.  It performs no feature/label splitting or
    feedback-maturity checks: those belong to the experiment runner.
    """

    def fit(self, X, y, sample_weight=None, mode="structured", max_iter=100, l2=0.01):
        x = _features(X)
        n, d = x.shape
        if n == 0:
            raise ValueError("cannot fit an empty dataset")
        y, w = _labels_and_weights(y, sample_weight, n)
        if mode not in ("structured", "joint_nll"):
            raise ValueError("mode must be structured or joint_nll")
        if not np.isfinite(l2) or l2 < 0 or int(max_iter) != max_iter or max_iter < 1:
            raise ValueError("l2 must be finite/nonnegative and max_iter a positive integer")
        k = len(STATES)
        # A single uniform pseudo-observation keeps every initial state finite.
        # Counts use the effective row scale n, independent of weight units.
        counts = np.bincount(y, weights=w * n, minlength=k)
        prior = (counts + 1.0 / k) / (n + 1.0)
        parameters = np.zeros((d + 1, k), dtype=float)
        parameters[d] = np.log(prior)
        parameters[d] -= parameters[d].mean()

        def objective(flat):
            theta = flat.reshape(d + 1, k)
            score, dz = loss_and_grad(x @ theta[:d] + theta[d], y, w, mode)
            penalty = 0.5 * l2 * np.sum(theta[:d] ** 2)
            derivative = np.empty_like(theta)
            derivative[:d] = np.asarray(x.T @ dz) + l2 * theta[:d]
            derivative[d] = dz.sum(axis=0)
            return score + penalty, derivative.ravel()

        initial_objective = float(objective(parameters.ravel())[0])
        result = minimize(
            objective, parameters.ravel(), jac=True, method="L-BFGS-B",
            options={"maxiter": int(max_iter), "ftol": 1e-10, "gtol": 1e-6, "maxls": 30},
        )
        fitted = result.x.reshape(d + 1, k)
        self.coef_ = fitted[:d].copy()
        self.intercept_ = fitted[d].copy()
        self.n_features_in_ = d
        self.classes_ = np.arange(k)
        self.initial_prior_ = prior
        final_score = loss_and_grad(x @ self.coef_ + self.intercept_, y, w, mode)[0]
        self.fit_receipt_ = dict(
            mode=mode, n_rows=n, n_features=d, n_states=k, l2=float(l2),
            max_iter=int(max_iter), converged=bool(result.success),
            status=int(result.status), message=str(result.message),
            iterations=int(result.nit), evaluations=int(result.nfev),
            initial_objective=initial_objective, final_objective=float(result.fun),
            final_data_loss=float(final_score),
            max_abs_gradient=float(np.max(np.abs(result.jac))),
            observed_states=int(np.count_nonzero(counts)),
        )
        return self

    def predict_proba(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict_proba")
        x = _features(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("feature count differs from training")
        logits = x @ self.coef_ + self.intercept_
        return np.exp(logits - logsumexp(logits, axis=1)[:, None])
