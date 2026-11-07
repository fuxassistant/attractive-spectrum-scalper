"""Frozen causal observation policy; no future targets, fills or portfolio logic.

An admitted contact first qualifies from its completed place history. A qualified
contact is watched for at most 60 seconds. A reaction must remain beyond the
frozen boundary and be present in a fresh native publication at least two seconds
after its onset. A publication returning inside cancels that reaction, including
at its nominal confirmation deadline. This differs deliberately from retrospective
held-quote first-event labels. Acceptance is an observed supported inside-time fact.

The watch/session timer wins equality before a new publication. Quote support is
strictly younger than max_quote_age. Support failure ends this watch permanently;
fresh later data never repairs it. A shorter live prefix returns WATCH, not expiry.
"""
from collections.abc import Mapping
import json
import math
from pathlib import Path

import numpy as np
from numba import njit

NS = 1_000_000_000
TICK = 100_000_000
_FROZEN = json.loads((Path(__file__).with_name("config.json")).read_text(encoding="utf-8"))
DEFAULT_POLICY = dict(_FROZEN["policy"])
_CUTOFF_HOUR, _CUTOFF_MINUTE = map(int, _FROZEN["session"]["last_signal_utc"].split(":"))

STATUS_RU = {"SIGNAL": "Сигнал", "WAIT": "Пропуск", "WATCH": "Наблюдение",
             "UNSUPPORTED": "Наблюдение прервано"}
TACTIC_RU = {"REJECTION": "Отказ на сторону подхода", "ACCEPT_BREAK": "Выход после пребывания внутри"}
REASON_RU = {
    "QUALIFICATION_FAILED": "Недостаточная история места",
    "REACTION_REJECTION": "Подтверждён возврат на сторону подхода",
    "REACTION_ACCEPT_BREAK": "Подтверждён выход после известного пребывания внутри",
    "FAST_PASS_WITHOUT_ACCEPTANCE": "Проход подтвердился раньше принятия внутри",
    "SPREAD": "Спред на подтверждении превышает допуск",
    "WATCH_EXPIRED": "Время наблюдения истекло",
    "SESSION_CUTOFF": "Последний допустимый срок сигнала достигнут",
    "INVALID_QUOTE": "Котировка невалидна",
    "EPOCH_CHANGE": "Сменилась эпоха источника",
    "QUOTE_AGE_EXPIRED": "Возраст котировки достиг предела",
    "WAITING_FOR_REACTION": "Ожидается реакция у области",
    "WAITING_FOR_CONFIRMATION": "Реакция началась; подтверждение ещё неизвестно",
}
_TRACE_EVENTS = {
    1: "ACCEPTED_IN", 2: "REJECTION_PENDING", 3: "ACCEPT_BREAK_PENDING",
    4: "REACTION_CANCELLED", 5: "REACTION_CONFIRMED",
}


def _int(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _number(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _policy(config):
    result = dict(DEFAULT_POLICY)
    if config is not None:
        if not isinstance(config, Mapping) or set(config) - set(result):
            raise ValueError("config must contain only frozen policy parameter names")
        result.update(config)
    for key, value in result.items():
        minimum = 0 if key in ("min_previous_dwell_seconds", "min_recent_three_dwell_seconds") else 1
        result[key] = _int(key, value)
        if result[key] < minimum:
            raise ValueError(f"{key} must be >= {minimum}")
    return result


def _qualification(past, origin, cfg):
    count = _number(past.get("prior_visits"))
    previous_dwell = _number(past.get("previous_dwell_seconds"))
    age = _number(past.get("absence_seconds"))
    raw = past.get("prior_visits_json")
    try:
        visits = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(visits, list):
            raise ValueError("Missing completed visits")
        visits = visits[-3:]
        known = len(visits) >= min(3, cfg["min_prior_visits"])
        dwell_values = []
        identities = []
        ends = []
        for visit in visits:
            if not isinstance(visit, Mapping):
                raise ValueError("Malformed completed visit")
            start = _int("history.start_ns", visit.get("start_ns"))
            end = _int("history.end_ns", visit.get("end_ns"))
            dwell = _number(visit.get("dwell_seconds"))
            known &= start <= end < origin and dwell is not None and dwell >= 0
            dwell_values.append(dwell)
            identities.append((start, end))
            ends.append(end)
        known &= len(set(identities)) == len(identities) and ends == sorted(ends)
        total = float(sum(dwell_values)) if all(x is not None for x in dwell_values) else None
    except (TypeError, ValueError, json.JSONDecodeError):
        visits, total, known = [], None, False
    gates = [
        dict(id="prior_visits", actual=count, threshold=cfg["min_prior_visits"],
             passed=count is not None and count.is_integer() and count >= cfg["min_prior_visits"]),
        dict(id="previous_dwell_seconds", actual=previous_dwell, threshold=cfg["min_previous_dwell_seconds"],
             passed=previous_dwell is not None and previous_dwell >= cfg["min_previous_dwell_seconds"]),
        dict(id="recent_three_dwell_seconds", actual=total, threshold=cfg["min_recent_three_dwell_seconds"],
             passed=total is not None and total >= cfg["min_recent_three_dwell_seconds"]),
        dict(id="previous_departure_age_seconds", actual=age, threshold=cfg["max_previous_departure_age_seconds"],
             passed=age is not None and 0 <= age <= cfg["max_previous_departure_age_seconds"]),
        dict(id="completed_history_known", actual=bool(known), threshold=True, passed=bool(known)),
    ]
    return gates, dict(qualified=all(x["passed"] for x in gates), recent_visits=len(visits),
                       recent_three_dwell_seconds=total,
                       failed_gates=[x["id"] for x in gates if not x["passed"]])


def quote_arrays(q):
    """Constant-work conversion for a frame or reused array mapping."""
    result = {}
    for name in ("available_ns", "source_ordinal", "bid_nano", "ask_nano", "valid", "epoch"):
        if name not in q:
            raise ValueError(f"Missing quote column {name}")
        values = np.asarray(q[name])
        if values.ndim != 1 or (values.dtype.kind != "b" if name == "valid" else values.dtype != np.dtype("int64")):
            raise ValueError(f"{name} requires a one-dimensional {'bool' if name == 'valid' else 'int64'} array")
        result[name] = values
    if not len(result["available_ns"]) or len({len(x) for x in result.values()}) != 1:
        raise ValueError("Nonempty equally sized quote arrays required")
    return result


@njit(cache=True)
def _reaction(price, low, high, pad, approach_side):
    if price <= low - pad:
        return 1 if approach_side == -1 else 2
    if price >= high + pad:
        return 1 if approach_side == 1 else 2
    return 0


@njit(cache=True)
def _watch(times, bid, ask, valid, epoch, low, high, approach_side, frontier,
           deadline, accept_duration, confirm_duration, reaction_distance,
           max_age, max_spread):
    # code 0 WATCH, 1 SIGNAL REJECTION, 2 SIGNAL ACCEPT_BREAK, 3 WAIT fast pass,
    # 4 WAIT spread, 5 WAIT deadline, 6 invalid, 7 epoch, 8 stale.
    last = 0
    accepted_at = np.int64(-1)
    inside_since = times[0]
    pending = 0
    pending_since = np.int64(-1)
    trace = []
    for index in range(1, len(times)+1):
        terminal = index == len(times)
        at = frontier if terminal else times[index]
        expiry = times[last] + max_age
        if inside_since >= 0 and accepted_at < 0:
            accept_due = inside_since + accept_duration
            if accept_due <= at and accept_due < expiry and accept_due < deadline:
                accepted_at = accept_due
                trace.append((1, accept_due, last))
        # The fixed policy clock wins equality, including an age expiry tied
        # exactly to the end of this watch. No signal can occur on that clock.
        if deadline <= at and deadline <= expiry:
            return 5, deadline, last, accepted_at, pending, pending_since, trace
        if expiry <= at:
            return 8, expiry, last, accepted_at, pending, pending_since, trace
        if terminal:
            return 0, frontier, last, accepted_at, pending, pending_since, trace
        if not valid[index] or bid[index] <= 0 or ask[index] <= bid[index] or epoch[index] < 0:
            return 6, at, index, accepted_at, pending, pending_since, trace
        if epoch[index] != epoch[0]:
            return 7, at, index, accepted_at, pending, pending_since, trace
        if low <= bid[index] < high:
            if inside_since < 0:
                inside_since = at
        else:
            inside_since = np.int64(-1)
        reaction = _reaction(bid[index], low, high, reaction_distance, approach_side)
        if reaction != pending:
            if pending != 0:
                trace.append((4, at, index))
            pending = reaction
            pending_since = at if reaction else np.int64(-1)
            if reaction:
                trace.append((2 if reaction == 1 else 3, at, index))
        elif reaction and at-pending_since >= confirm_duration:
            # Current publication must still support the reaction. Reading it
            # precedes this check: no signal from a stale held-quote timer.
            trace.append((5, at, index))
            if ask[index]-bid[index] > max_spread:
                return 4, at, index, accepted_at, pending, pending_since, trace
            if reaction == 2 and accepted_at < 0:
                return 3, at, index, accepted_at, pending, pending_since, trace
            return reaction, at, index, accepted_at, pending, pending_since, trace
        last = index
    return 0, frontier, last, accepted_at, pending, pending_since, trace


def evaluate_contact(q, past, coverage_end_ns, config=None, signal_cutoff_ns=None):
    """Issue the first causal decision, or WATCH for an unfinished live prefix.

    ``past.origin_index`` addresses q as passed, not a reconstructed timestamp.
    ``signal_cutoff_ns`` is an absolute session deadline, never a prior signal.
    Portfolio occupancy and cooldown belong to the caller. ``qualified`` uses
    only the five t0 history gates. ``observed`` means the decision is final;
    WATCH has observed=False. All indices in the trace address the supplied tape.
    """
    cfg = _policy(config)
    a = quote_arrays(q)
    oi = _int("origin_index", past["origin_index"])
    origin = _int("t_ns", past["t_ns"])
    ordinal = _int("source_ordinal", past["source_ordinal"])
    low = _int("zone_low_nano", past["zone_low_nano"])
    high = _int("zone_high_nano", past["zone_high_nano"])
    side = _int("approach_side", past["approach_side"])
    coverage = _int("coverage_end_ns", coverage_end_ns)
    if not 0 <= oi < len(a["available_ns"]) or coverage < origin or origin < 0:
        raise ValueError("Invalid origin index or observation frontier")
    if a["available_ns"][oi] != origin or a["source_ordinal"][oi] != ordinal:
        raise ValueError("Origin index must identify its exact native publication")
    if side not in (-1, 1) or not 0 < low < high or low % TICK or high % TICK:
        raise ValueError("A valid tick-grid POI and approach side are required")
    if not low <= int(a["bid_nano"][oi]) < high:
        raise ValueError("Origin must be an actual in-cell BID publication")
    if signal_cutoff_ns is None:
        cutoff = origin // (86400*NS) * (86400*NS) + (_CUTOFF_HOUR*3600+_CUTOFF_MINUTE*60)*NS
    else:
        cutoff = _int("signal_cutoff_ns", signal_cutoff_ns)
    watch_end = origin + cfg["watch_seconds"]*NS
    deadline = min(watch_end, cutoff)
    if watch_end > np.iinfo(np.int64).max:
        raise ValueError("Watch clock overflow")
    gates, qualification = _qualification(past, origin, cfg)
    trace = []

    def record(event, at, index, reason):
        return dict(t_ns=int(at), index=int(index), ordinal=int(a["source_ordinal"][index]),
                    event=event, reason=reason)

    def finish(status, reason, at, index, tactic=None, accepted_at=None, reaction_onset=None):
        physical = (side if tactic == "REJECTION" else -side) if status == "SIGNAL" else 0
        return dict(origin_id=str(past.get("origin_id", f"{origin}:{ordinal}")),
                    status=status, reason=reason, reason_ru=REASON_RU[reason],
                    tactic=tactic, side=physical, observed=status != "WATCH",
                    qualified=qualification["qualified"], decision_ns=int(at),
                    decision_index=int(index), decision_ordinal=int(a["source_ordinal"][index]),
                    decision_bid_nano=int(a["bid_nano"][index]) if status == "SIGNAL" else None,
                    origin_ns=origin, watch_deadline_ns=int(deadline),
                    accepted_in_ns=None if accepted_at is None or accepted_at < 0 else int(accepted_at),
                    reaction_onset_ns=None if reaction_onset is None or reaction_onset < 0 else int(reaction_onset),
                    gates=gates, qualification=qualification, trace=trace)

    origin_good = bool(a["valid"][oi] and a["bid_nano"][oi] > 0 and
                       a["ask_nano"][oi] > a["bid_nano"][oi] and a["epoch"][oi] >= 0)
    if not origin_good:
        trace.append(record("ABANDON", origin, oi, "INVALID_QUOTE"))
        return finish("UNSUPPORTED", "INVALID_QUOTE", origin, oi)
    if not qualification["qualified"]:
        trace.append(record("WAIT", origin, oi, "QUALIFICATION_FAILED"))
        return finish("WAIT", "QUALIFICATION_FAILED", origin, oi)
    if cutoff <= origin:
        trace.append(record("WAIT", origin, oi, "SESSION_CUTOFF"))
        return finish("WAIT", "SESSION_CUTOFF", origin, oi)
    trace.append(record("WATCH", origin, oi, "WAITING_FOR_REACTION"))
    frontier = min(coverage, deadline)
    # The initial screen is exactly the origin publication, including when
    # later source ordinals share its timestamp. A positive reveal admits them.
    stop = oi+1 if coverage == origin else int(np.searchsorted(a["available_ns"], frontier, side="right"))
    window = {key: values[oi:stop] for key, values in a.items()}
    times = window["available_ns"]
    order = window["source_ordinal"]
    if np.any(np.diff(times) < 0) or np.any((np.diff(times) == 0) & (np.diff(order) <= 0)):
        raise ValueError("Watch publications require total native order")
    code, at, local, accepted, reaction, onset, events = _watch(
        times, window["bid_nano"], window["ask_nano"], window["valid"], window["epoch"],
        low, high, side, frontier, deadline, cfg["accept_seconds"]*NS,
        cfg["confirmation_seconds"]*NS, cfg["reaction_ticks"]*TICK,
        cfg["max_quote_age_seconds"]*NS, cfg["max_spread_ticks"]*TICK)
    index = oi + local
    for event, when, event_index in events:
        name = _TRACE_EVENTS[event]
        trace.append(record(name, when, oi+event_index, name))
    if code in (1, 2, 3, 4):
        spread = int(a["ask_nano"][index]-a["bid_nano"][index])/TICK
        gates.append(dict(id="signal_spread_ticks", actual=spread, threshold=cfg["max_spread_ticks"],
                          passed=spread <= cfg["max_spread_ticks"]))
        if reaction == 2:
            gates.append(dict(id="accepted_before_break", actual=bool(accepted >= 0 and accepted < at),
                              threshold=True, passed=bool(accepted >= 0 and accepted < at)))
    if code in (1, 2):
        tactic = "REJECTION" if code == 1 else "ACCEPT_BREAK"
        reason = "REACTION_REJECTION" if code == 1 else "REACTION_ACCEPT_BREAK"
        trace.append(record("SIGNAL", at, index, reason))
        return finish("SIGNAL", reason, at, index, tactic, accepted, onset)
    if code in (3, 4, 5):
        reason = ("FAST_PASS_WITHOUT_ACCEPTANCE" if code == 3 else "SPREAD" if code == 4 else
                  "SESSION_CUTOFF" if cutoff <= watch_end else "WATCH_EXPIRED")
        trace.append(record("WAIT", at, index, reason))
        return finish("WAIT", reason, at, index, accepted_at=accepted, reaction_onset=onset)
    if code in (6, 7, 8):
        reason = {6: "INVALID_QUOTE", 7: "EPOCH_CHANGE", 8: "QUOTE_AGE_EXPIRED"}[code]
        trace.append(record("ABANDON", at, index, reason))
        return finish("UNSUPPORTED", reason, at, index, accepted_at=accepted, reaction_onset=onset)
    reason = "WAITING_FOR_CONFIRMATION" if reaction else "WAITING_FOR_REACTION"
    return finish("WATCH", reason, at, index, accepted_at=accepted, reaction_onset=onset)
