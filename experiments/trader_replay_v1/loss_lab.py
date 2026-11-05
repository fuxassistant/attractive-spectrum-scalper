"""Inspect the existing opening-model losses without changing or fitting them.

All path derivatives are with respect to seven softmax logits, never market
price, elapsed time, position size, or realized equity. Curves change one logit
while holding the other six fixed. The event/time target remains discrete.
The replay must withhold this laboratory's realized target until it is revealed.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp, softmax

from experiments.opening_potential_v1.model import EVENT, TIME, path_loss_grad
from experiments.opening_potential_v1.targets import HORIZON_SECONDS

STATE_LABELS = (
    "TAKE · до 60 с включительно",
    "TAKE · после 60 до 180 с включительно",
    "TAKE · после 180 до 300 с, не включая 300",
    "STOP · до 60 с включительно",
    "STOP · после 60 до 180 с включительно",
    "STOP · после 180 до 300 с, не включая 300",
    "TIMEOUT · ни TAKE, ни STOP до 300 с",
)
RETENTION_LABELS = (
    "+1R не достигнут за 300 с",
    "+1R достигнут; без возврата к 0; финиш ниже +0.5R",
    "+1R достигнут; без возврата к 0; финиш не ниже +0.5R",
    "+1R достигнут; возврат к 0 был; финиш ниже +0.5R",
    "+1R достигнут; возврат к 0 был; финиш не ниже +0.5R",
)
PROBABILITY_FLOOR = 1e-12


def _probabilities(values, size):
    p = np.asarray(values, dtype=float)
    if p.shape != (size,) or not np.isfinite(p).all():
        raise ValueError(f"Expected {size} finite probability weights")
    if (p < 0).any() or not np.isfinite(p.sum()) or p.sum() <= 0:
        raise ValueError("Probability weights must be nonnegative with positive finite sum")
    normalized = p / p.sum()
    adjusted = np.maximum(normalized, PROBABILITY_FLOOR)
    adjusted /= adjusted.sum()
    return adjusted, {
        "input_sum": float(p.sum()),
        "normalized": not math.isclose(float(p.sum()), 1., rel_tol=0., abs_tol=1e-12),
        "floor": PROBABILITY_FLOOR,
        "floor_applied": bool((normalized < PROBABILITY_FLOOR).any()),
    }


def _target(value, size):
    if value is None or value == -1:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("Target index must be an integer, -1, or None")
    if not 0 <= value < size:
        raise ValueError(f"Target index must be between 0 and {size - 1}")
    return int(value)


def _rate(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Learning rate must be finite and nonnegative")
    return value


def _description(y):
    if y is None:
        return None
    return {"index": y, "event": ("TAKE", "STOP", "TIMEOUT")[int(EVENT[y])],
            "time_bin": int(TIME[y]), "label": STATE_LABELS[y]}


def _decompose(z, y):
    """Numerically stable component values and analytic logit derivatives."""
    p = softmax(z)
    chosen_event = EVENT == EVENT[y]
    event_p = np.zeros(7)
    event_p[chosen_event] = softmax(z[chosen_event])
    joint_grad = p.copy()
    joint_grad[y] -= 1
    cdf = np.array([p[TIME <= k].sum() for k in range(3)])
    observed_cdf = np.array([TIME[y] <= k for k in range(3)], float)
    delta = cdf - observed_cdf
    dp = np.zeros(7)
    for k in range(3):
        dp[TIME <= k] += (2 / 3) * delta[k]
    rps_grad = p * (dp - p @ dp)
    raw = {
        "joint_nll": float(logsumexp(z) - z[y]),
        "event_nll": float(logsumexp(z) - logsumexp(z[chosen_event])),
        "time_rps": float(np.mean(delta ** 2)),
    }
    weights = {"joint_nll": .5, "event_nll": .5, "time_rps": .25}
    gradients = {"joint_nll": joint_grad, "event_nll": p - event_p, "time_rps": rps_grad}
    return ({name: {"raw": value, "weight": weights[name], "weighted": weights[name] * value}
             for name, value in raw.items()},
            {name: (weights[name] * g).tolist() for name, g in gradients.items()},
            cdf.tolist(), observed_cdf.tolist())


def inspect_loss(probabilities, target_state, *, learning_rate=.5, focus_index=None):
    """Return a JSON-safe view of one observation's exact existing path loss.

    Probability inputs are normalized; zero/tiny probabilities are floored at
    1e-12 to make finite editable logits. Any adjustment is disclosed. Unknown
    targets (-1/None) return no loss or gradient. The returned gradient is for
    one observation (N=1); model training averages it over the training batch
    and additionally applies parameter regularization.
    """
    p, adjustment = _probabilities(probabilities, 7)
    y = _target(target_state, 7)
    rate = _rate(learning_rate)
    focus = _target(focus_index, 7)
    z = np.log(p)
    z -= z.mean()
    result = {
        "status": "unknown" if y is None else "known",
        "probabilities": p.tolist(), "logits": z.tolist(),
        "input_adjustment": adjustment, "state_labels": list(STATE_LABELS),
        "target": _description(y), "loss": None, "components": None,
        "gradient": None, "component_gradients": None, "after_step": None,
        "curve": [], "gradient_check": None, "focus_index": focus,
        "gradient_coordinate": "dL/d softmax logits (one observation; no regularization)",
        "formula": "0.5 joint NLL + 0.5 event NLL + 0.25 mean time-CDF squared error",
        "time_boundaries_seconds": [60, 180, HORIZON_SECONDS],
        "caution": "A loss step changes a forecast for a revealed example; it is not a new market forecast or evidence of profit.",
    }
    if y is None:
        return result
    loss, gradient = path_loss_grad(z[None, :], np.array([y]))
    gradient = gradient[0]
    components, component_gradients, cdf, observed_cdf = _decompose(z, y)
    focus = y if focus is None else focus
    numeric = np.empty(7)
    epsilon = 1e-5
    for j in range(7):
        upper, lower = z.copy(), z.copy()
        upper[j] += epsilon
        lower[j] -= epsilon
        numeric[j] = (path_loss_grad(upper[None, :], np.array([y]))[0] -
                      path_loss_grad(lower[None, :], np.array([y]))[0]) / (2 * epsilon)
    new_z = z - rate * gradient
    if not np.isfinite(new_z).all():
        raise ValueError("Learning rate gives nonfinite updated logits")
    new_loss = path_loss_grad(new_z[None, :], np.array([y]))[0]
    curve = []
    for offset in np.linspace(-4, 4, 65):
        point = z.copy()
        point[focus] += offset
        point_loss, point_grad = path_loss_grad(point[None, :], np.array([y]))
        curve.append({"logit_offset": float(offset), "logit": float(point[focus]),
                      "probability": float(softmax(point)[focus]), "loss": point_loss,
                      "gradient": float(point_grad[0, focus])})
    result.update({
        "loss": loss, "components": components, "gradient": gradient.tolist(),
        "component_gradients": component_gradients,
        "predicted_time_cdf": cdf, "observed_time_cdf": observed_cdf,
        "focus_index": focus,
        "after_step": {"learning_rate": rate, "logits": new_z.tolist(),
                       "probabilities": softmax(new_z).tolist(), "loss": new_loss,
                       "delta_loss": new_loss - loss},
        "curve": curve,
        "gradient_check": {"method": "central finite difference", "epsilon": epsilon,
                           "numeric": numeric.tolist(),
                           "max_abs_error": float(abs(numeric - gradient).max()),
                           "passed": bool(np.allclose(numeric, gradient, atol=1e-7, rtol=1e-6))},
    })
    return result


def inspect_retention(probabilities, target_state, *, learning_rate=.5):
    """The independent five-state full-horizon shadow-path NLL head."""
    p, adjustment = _probabilities(probabilities, 5)
    y = _target(target_state, 5)
    rate = _rate(learning_rate)
    result = {"status": "unknown" if y is None else "known", "probabilities": p.tolist(),
              "state_labels": list(RETENTION_LABELS), "target_index": y,
              "input_adjustment": adjustment, "loss": None, "gradient": None,
              "after_step": None, "gradient_coordinate": "dNLL/d retention softmax logits",
              "scope": "Full 300-second shadow path, including time after fixed-action exit"}
    if y is None:
        return result
    z = np.log(p)
    gradient = p.copy()
    gradient[y] -= 1
    after = z - rate * gradient
    if not np.isfinite(after).all():
        raise ValueError("Learning rate gives nonfinite updated logits")
    loss = float(logsumexp(z) - z[y])
    after_loss = float(logsumexp(after) - after[y])
    result.update({"loss": loss, "gradient": gradient.tolist(),
                   "after_step": {"learning_rate": rate, "probabilities": softmax(after).tolist(),
                                  "loss": after_loss, "delta_loss": after_loss - loss}})
    return result


def inspect_mean(prediction, realized, *, learning_rate=.5, name="clean"):
    """One independent conditional-mean head: .5*(prediction-realized)^2."""
    prediction = float(prediction)
    if not math.isfinite(prediction):
        raise ValueError("Mean prediction must be finite")
    rate = _rate(learning_rate)
    known = realized is not None and math.isfinite(float(realized))
    result = {"name": name, "prediction_R": prediction, "realized_R": float(realized) if known else None,
              "status": "known" if known else "unknown", "loss": None, "gradient": None,
              "after_step": None, "gradient_coordinate": "d(.5 squared error)/d predicted mean in R",
              "regularization_included": False}
    if not known:
        return result
    delta = prediction - float(realized)
    loss = .5 * delta ** 2
    new_prediction = prediction - rate * delta
    after_loss = .5 * (new_prediction - float(realized)) ** 2
    if not all(math.isfinite(v) for v in (delta, loss, new_prediction, after_loss)):
        raise ValueError("Mean loss or update is nonfinite")
    result.update({"loss": loss, "gradient": delta,
                   "after_step": {"learning_rate": rate, "prediction_R": new_prediction,
                                  "loss": after_loss, "delta_loss": after_loss - loss}})
    return result


def inspect_heads(path_probabilities, target_state, *, retention_probabilities=None,
                  retention_target=None, predicted_clean_R=None, realized_clean_R=None,
                  predicted_economic_R=None, realized_economic_R=None, learning_rate=.5):
    """Keep four separately fitted objectives visibly separate; do not sum them."""
    return {
        "path": inspect_loss(path_probabilities, target_state, learning_rate=learning_rate),
        "retention": None if retention_probabilities is None else inspect_retention(
            retention_probabilities, retention_target, learning_rate=learning_rate),
        "clean_mean": None if predicted_clean_R is None else inspect_mean(
            predicted_clean_R, realized_clean_R, learning_rate=learning_rate, name="clean"),
        "economic_mean": None if predicted_economic_R is None else inspect_mean(
            predicted_economic_R, realized_economic_R, learning_rate=learning_rate, name="economic"),
        "combined_loss": None,
        "note": "These heads have separate parameters and losses; no combined trading objective is fitted.",
    }


def state_from_event(event, seconds):
    """The existing target's event-time encoding, including deadline precedence.

    This is an encoding helper for an observed first event, not a quote-path
    detector. TAKE/STOP at or after 300 seconds maps to TIMEOUT because no
    earlier first event was supplied. UNKNOWN remains unknown.
    """
    event = str(event).upper()
    if event == "UNKNOWN":
        return -1
    if event not in ("TAKE", "STOP", "TIMEOUT"):
        raise ValueError("Expected TAKE, STOP, TIMEOUT, or UNKNOWN")
    seconds = float(seconds)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Event seconds must be finite and nonnegative")
    if event == "TIMEOUT" or seconds >= HORIZON_SECONDS:
        return 6
    return (0 if event == "TAKE" else 3) + int(seconds > 60) + int(seconds > 180)


def prefix_label(event, event_seconds, elapsed_seconds, *, support_known=True):
    """Describe only the observed prefix and the strict 300-second target delay.

    A supplied later event is hidden until elapsed_seconds reaches it. The
    caller must pass only support information known by the replay cursor.
    An early stopped action is observable, but the existing full-H path target
    remains unreleased and can still become UNKNOWN after a later support gap.
    """
    event = str(event).upper()
    if event not in ("TAKE", "STOP", "TIMEOUT", "UNKNOWN"):
        raise ValueError("Expected TAKE, STOP, TIMEOUT, or UNKNOWN")
    elapsed = float(elapsed_seconds)
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Elapsed seconds must be finite and nonnegative")
    seconds = None if event_seconds is None else float(event_seconds)
    if seconds is not None and (not math.isfinite(seconds) or seconds < 0):
        raise ValueError("Event seconds must be finite and nonnegative")
    if event in ("TAKE", "STOP") and seconds is None:
        raise ValueError("TAKE/STOP requires a first-event time")
    early = event in ("TAKE", "STOP") and seconds < HORIZON_SECONDS and seconds <= elapsed
    observed = event if early else ("TIMEOUT" if elapsed >= HORIZON_SECONDS and support_known else "PENDING")
    if not support_known and not early:
        observed = "UNKNOWN"
    released = elapsed >= HORIZON_SECONDS
    training_state = (state_from_event(event, seconds) if early else 6) if released and support_known else -1
    if event == "UNKNOWN" and released:
        training_state = -1
        observed = "UNKNOWN" if not early else observed
    return {"elapsed_seconds": elapsed, "observed_action_event": observed,
            "observed_event_seconds": seconds if early else (float(HORIZON_SECONDS) if observed == "TIMEOUT" else None),
            "target_released": released, "training_state_index": training_state,
            "training_state_label": STATE_LABELS[training_state] if training_state >= 0 else "UNKNOWN / ещё не доступен",
            "full_horizon_supported": bool(support_known) if released else None,
            "maturity_seconds": HORIZON_SECONDS}


def temporal_boundary_audit(probabilities):
    """Counterfactual target-time inspection, not a claimed tape observation.

    Fixed forecast; move the supplied first-event time around all three edges.
    A 1-microsecond change can change a hard label and its loss discontinuously.
    """
    p, adjustment = _probabilities(probabilities, 7)
    z = np.log(p)[None, :]
    rows = []
    for event in ("TAKE", "STOP"):
        for boundary in (60, 180, HORIZON_SECONDS):
            for offset in (-1e-6, 0., 1e-6):
                seconds = boundary + offset
                state = state_from_event(event, seconds)
                loss, gradient = path_loss_grad(z, np.array([state]))
                rows.append({"supplied_event": event, "event_seconds": seconds,
                             "boundary_seconds": boundary, "offset_seconds": offset,
                             "target_state": state, "target_label": STATE_LABELS[state],
                             "loss": loss, "gradient": gradient[0].tolist()})
    return {"kind": "counterfactual timing audit", "probabilities": p.tolist(),
            "input_adjustment": adjustment, "rows": rows,
            "note": "Hard time labels can jump at 60/180/300 s. The smooth loss curve and its gradient are with respect to forecast logits, not event time."}
