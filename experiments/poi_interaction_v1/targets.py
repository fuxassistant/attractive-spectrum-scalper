"""First *new* native-BID transition after a causally admitted POI retest.

Admission/birth/history belong to the ledger, not this future evaluator.  The
origin is an actual in-cell publication, identified by its index and source
ordinal.  A later ordinal at the same nanosecond is future; origin itself is not.

The cell is half-open [low, high). Far means BID <= low-distance or
BID >= high+distance. REJECT returns to the approach side (-1 below, +1 above);
PASS goes to the opposite side; ACCEPT_IN is continuous supported in-cell time.
These are descriptive first confirmations, not trading profits or participant
intent. Their later sequence is retained in ``shadow_transitions``.

Supported quote time is [publication, publication+max_age), strictly. Timers
fire before a same-time next publication, except age expiry censors first and
the exact horizon wins as NONE. An invalid publication at H still makes the
full-H contract unknown. A known early event survives a later support break as
an observed fact, but training admission waits for complete support through H.
All clocks/prices use integers; no interpolation or floating timestamp clocks.
"""

from dataclasses import asdict, dataclass, fields
from collections.abc import Mapping

import numpy as np
from numba import njit


NS = 1_000_000_000
TICK = 100_000_000
EVENTS = {0: "UNKNOWN", 1: "REJECT", 2: "PASS", 3: "ACCEPT_IN", 4: "NONE"}
RESIDUAL_EVENTS = {0: "UNKNOWN", 1: "UP", 2: "DOWN", 3: "NONE"}
CENSOR_REASONS = {0: None, 1: "QUOTE_AGE_EXPIRED", 2: "INVALID_QUOTE", 3: "EPOCH_CHANGE"}


@dataclass(frozen=True)
class TargetConfig:
    horizon_seconds: int = 300
    width_ticks: int = 10
    far_distance_ticks: int = 10
    far_confirmation_seconds: int = 3
    accept_inside_seconds: int = 10
    max_quote_age_seconds: int = 30
    residual_distance_ticks: int = 10
    tick_nano: int = TICK

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{field.name} must be a positive integer")


DEFAULT_CONFIG = TargetConfig()


def _config(value):
    if value is None:
        return DEFAULT_CONFIG
    if isinstance(value, TargetConfig):
        return value
    if isinstance(value, Mapping):
        return TargetConfig(**value)
    raise TypeError("config must be TargetConfig or a mapping of its fields")


def quote_arrays(q):
    """Make reusable zero-copy arrays from a frame/mapping, without a tape scan.

    Callers can reuse this mapping for many origins. Required columns are
    available_ns, bid_nano, valid, epoch, source_ordinal. Optional ask_nano is
    used only to validate the source quote, never to measure a price outcome.
    Ordering is checked only inside each evaluated origin window.
    """
    names = ("available_ns", "bid_nano", "valid", "epoch", "source_ordinal")
    result = {}
    for name in names:
        if name not in q:
            raise ValueError(f"Missing quote column: {name}")
        values = np.asarray(q[name])
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if name == "valid":
            if values.dtype.kind != "b":
                raise ValueError("valid must be a boolean array")
        elif values.dtype != np.dtype("int64"):
            raise ValueError(f"{name} must be int64")
        result[name] = values
    size = len(result["available_ns"])
    if not size or any(len(value) != size for value in result.values()):
        raise ValueError("Quote arrays must be nonempty and have equal lengths")
    if "ask_nano" in q:
        ask = np.asarray(q["ask_nano"])
        if ask.ndim != 1 or ask.dtype != np.dtype("int64") or len(ask) != size:
            raise ValueError("ask_nano must be a same-length int64 array")
        result["ask_nano"] = ask
    return result


@njit(cache=True)
def _state(price, low, high, distance, approach_side):
    if low <= price < high:
        return 3  # ACCEPT_IN timer
    if price <= low - distance:
        return 1 if approach_side == -1 else 2
    if price >= high + distance:
        return 1 if approach_side == 1 else 2
    return 0  # outside the core but not beyond a far boundary


@njit(cache=True)
def _scan(times, prices, good, epochs, ordinals, low, high, approach_side,
          horizon, coverage_end, far_distance, far_confirmation, accept_time,
          max_age, residual_distance):
    origin = times[0]
    deadline = origin + horizon
    end = min(coverage_end, deadline)
    initial_epoch = epochs[0]
    initial_price = prices[0]
    last_quote = origin
    last_ordinal = ordinals[0]
    state = 3
    onset = origin
    emitted = False
    first_code = 0
    first_onset = np.int64(-1)
    first_confirm = np.int64(-1)
    first_ordinal = np.int64(-1)
    residual_code = 0
    residual_confirm = np.int64(-1)
    residual_ordinal = np.int64(-1)
    censor = np.int64(-1)
    censor_reason = 0
    shadow = []
    # Include a terminal clock step even when no publication occurs at end.
    for index in range(1, len(times) + 1):
        terminal = index == len(times)
        current = end if terminal else times[index]
        expiry = last_quote + max_age
        duration = accept_time if state == 3 else far_confirmation
        due = onset + duration
        if state != 0 and not emitted and due <= current and due < deadline and due < expiry:
            shadow.append((state, onset, due, last_ordinal))
            emitted = True
            if first_code == 0:
                first_code = state
                first_onset = onset
                first_confirm = due
                first_ordinal = last_ordinal
        if expiry <= current:
            censor = expiry
            censor_reason = 1
            break
        if terminal:
            break
        if not good[index]:
            censor = current
            censor_reason = 2
            break
        if epochs[index] != initial_epoch:
            censor = current
            censor_reason = 3
            break
        # Price publications at exact H do not create an event. Their validity
        # still belongs to full-H support, including later ordinals at H.
        if current < deadline:
            if residual_code == 0:
                if prices[index] >= initial_price + residual_distance:
                    residual_code = 1
                elif prices[index] <= initial_price - residual_distance:
                    residual_code = 2
                if residual_code != 0:
                    residual_confirm = current
                    residual_ordinal = ordinals[index]
            next_state = _state(prices[index], low, high, far_distance, approach_side)
            if next_state != state:
                state = next_state
                onset = current
                emitted = False
        last_quote = current
        last_ordinal = ordinals[index]
    full = coverage_end >= deadline and censor < 0
    if full:
        if first_code == 0:
            first_code = 4
            first_confirm = deadline
        if residual_code == 0:
            residual_code = 3
            residual_confirm = deadline
    return (first_code, first_onset, first_confirm, first_ordinal,
            residual_code, residual_confirm, residual_ordinal, censor,
            censor_reason, full, shadow)


def _integer(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def evaluate_retest(q, origin_index, zone_low_nano, zone_high_nano,
                    approach_side, coverage_end_ns, config=None):
    """Evaluate supported future and frozen targets for one admitted retest.

    ``coverage_end_ns`` is the source/observation frontier, not the last quote
    timestamp. It may lie between publications, but cannot grant support beyond
    quote age. For a replay prefix pass the current visible clock here. Output
    observed facts can become known before H; both training labels remain
    UNKNOWN unless the whole horizon is supported. ``maturity_ns`` is always
    origin+H, including for early resolved outcomes. No probabilities/model are
    invented by this evaluator.
    """
    cfg = _config(config)
    arrays = quote_arrays(q)
    index = _integer("origin_index", origin_index)
    low = _integer("zone_low_nano", zone_low_nano)
    high = _integer("zone_high_nano", zone_high_nano)
    side = _integer("approach_side", approach_side)
    coverage = _integer("coverage_end_ns", coverage_end_ns)
    if index < 0 or index >= len(arrays["available_ns"]):
        raise ValueError("origin_index outside quote tape")
    if side not in (-1, 1):
        raise ValueError("approach_side must be -1 (below) or +1 (above)")
    if low <= 0 or high - low != cfg.width_ticks * cfg.tick_nano:
        raise ValueError("POI width must match the frozen width_ticks and tick_nano")
    if low % cfg.tick_nano or high % cfg.tick_nano:
        raise ValueError("POI boundaries must lie on the tick grid")
    origin = int(arrays["available_ns"][index])
    horizon = cfg.horizon_seconds * NS
    maturity = origin + horizon
    if origin < 0 or maturity > np.iinfo(np.int64).max or coverage < origin:
        raise ValueError("Invalid origin/coverage clock or horizon overflow")
    frontier = min(coverage, maturity)
    stop = int(np.searchsorted(arrays["available_ns"], frontier, side="right"))
    # Whole-source ordering is the loader's responsibility. This bounded check
    # catches inconsistent local source ordinals without scanning every day for
    # every retest.
    window = {key: value[index:stop] for key, value in arrays.items()}
    times = window["available_ns"]
    ordinals = window["source_ordinal"]
    if not len(times) or np.any(np.diff(times) < 0):
        raise ValueError("Quotes must be ordered by available_ns")
    if np.any((np.diff(times) == 0) & (np.diff(ordinals) <= 0)):
        raise ValueError("Equal-time publications require strictly increasing source_ordinal")
    prices = window["bid_nano"]
    if not low <= int(prices[0]) < high:
        raise ValueError("Origin must be an actual in-cell BID contact")
    good = window["valid"] & (prices > 0) & (window["epoch"] >= 0)
    if "ask_nano" in window:
        good &= window["ask_nano"] > prices
    if not good[0]:
        raise ValueError("Origin quote must be supported")
    result = _scan(times, prices, good, window["epoch"], ordinals, low, high, side,
                   horizon, frontier, cfg.far_distance_ticks * cfg.tick_nano,
                   cfg.far_confirmation_seconds * NS, cfg.accept_inside_seconds * NS,
                   cfg.max_quote_age_seconds * NS,
                   cfg.residual_distance_ticks * cfg.tick_nano)
    (first, onset, confirm, event_ordinal, residual, residual_confirm,
     residual_ordinal, censor, censor_reason, full, transitions) = result
    def optional(value):
        return int(value) if value >= 0 else None
    observed = dict(event=EVENTS[first], onset_ns=optional(onset),
                    confirm_ns=optional(confirm), source_ordinal=optional(event_ordinal),
                    known=bool(first))
    residual_observed = dict(event=RESIDUAL_EVENTS[residual],
                             confirm_ns=optional(residual_confirm),
                             source_ordinal=optional(residual_ordinal), known=bool(residual))
    return dict(
        origin_ns=origin, origin_index=index, origin_source_ordinal=int(ordinals[0]),
        entry_bid_nano=int(prices[0]), zone_low_nano=low, zone_high_nano=high,
        approach_side=side, maturity_ns=maturity, observed_until_ns=frontier,
        observed_first=observed, first_training_label=EVENTS[first] if full else "UNKNOWN",
        full_horizon_known=bool(full), censor_ns=optional(censor),
        censor_reason=CENSOR_REASONS[censor_reason],
        residual=dict(observed_first=residual_observed,
                      training_label=RESIDUAL_EVENTS[residual] if full else "UNKNOWN",
                      full_horizon_known=bool(full),
                      up_nano=int(prices[0]) + cfg.residual_distance_ticks * cfg.tick_nano,
                      down_nano=int(prices[0]) - cfg.residual_distance_ticks * cfg.tick_nano),
        shadow_transitions=[dict(event=EVENTS[code], onset_ns=int(start),
                                 confirm_ns=int(at), source_ordinal=int(ordinal))
                            for code, start, at, ordinal in transitions],
        config=asdict(cfg),
    )
