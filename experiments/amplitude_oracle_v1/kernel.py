"""One fixed-origin, multi-plan oracle on native executable BBO.

Prices and unsigned excursion magnitudes are USD/oz, durations are seconds.
A level touch or return is a market-order trigger, not a passive fill. A
pre-scheduled timeout fills exactly at the horizon. Other orders arrive after
latency and use the last valid quote at or before arrival. For tied publication
timestamps only the final book is observable. Timestamps returned as float64
are nanosecond offsets from the origin, never absolute epoch timestamps.
"""
import numpy as np
from numba import njit


PLAN_COLUMNS = ("side", "entry_price", "confirm_distance", "target_price",
                "stop_price", "hold_s", "grace_s", "extra_adverse")
RESULT_COLUMNS = ("status", "entry_delay_s", "hold_s", "net", "mae", "mfe",
                  "giveback", "entry_price", "exit_price", "entry_offset_ns",
                  "exit_offset_ns", "reason")
STATUS_NAMES = {0: "NO_ENTRY", 1: "COMPLETE", 2: "UNKNOWN", 3: "MISSED"}
REASON_NAMES = {
    0: "NO_TOUCH", 1: "NO_CONFIRM", 2: "TTL_LATENCY", 3: "TARGET",
    4: "HARD_STOP", 5: "GRACE_TIMER", 6: "EXTRA_ADVERSE", 7: "TIMEOUT",
    8: "DATA_GAP", 9: "TAPE_END", 10: "BAD_QUOTE", 11: "NO_ANCHOR",
}
NS = 1_000_000_000


@njit(cache=True)
def _bad_quote(bid, ask, i):
    return not (np.isfinite(bid[i]) and np.isfinite(ask[i])
                and bid[i] > 0 and ask[i] >= bid[i])


@njit(cache=True)
def _next_group(t, i):
    j = i + 1
    while j + 1 < t.size and t[j + 1] == t[j]:
        j += 1
    return j


@njit(cache=True)
def _advance(t, bid, ask, i, until, gap):
    """Visit intervening quote groups and verify continuous support."""
    while i + 1 < t.size and t[i + 1] <= until:
        j = _next_group(t, i)
        if t[j] - t[i] > gap:
            return i, 8
        if _bad_quote(bid, ask, j):
            return i, 10
        i = j
    if until > t[-1]:
        return i, 9
    if until - t[i] > gap:
        return i, 8
    return i, -1


@njit(cache=True)
def _entry(t, bid, ask, i, origin, plan, ttl, latency, gap):
    side, edge, confirm = plan[:3]
    expiry = origin + ttl
    inside = side * ((bid[i] + ask[i]) * .5 - edge) > 0
    touched = False
    while i + 1 < t.size and t[i + 1] <= expiry:
        j = _next_group(t, i)
        if t[j] - t[i] > gap:
            return 2, 8, -1, 0
        if _bad_quote(bid, ask, j):
            return 2, 10, -1, 0
        i = j
        dist = side * ((bid[i] + ask[i]) * .5 - edge)
        if inside and dist <= 0:
            touched = True
        if touched and (confirm == 0 or dist >= confirm):
            arrival = t[i] + latency
            if arrival > expiry:
                return 3, 2, -1, 0
            i, err = _advance(t, bid, ask, i, arrival, gap)
            if err >= 0:
                return 2, err, -1, 0
            return 1, -1, i, arrival
        if dist > 0:
            inside = True
    _, err = _advance(t, bid, ask, i, expiry, gap)
    if err >= 0:
        return 2, err, -1, 0
    return 0, int(touched), -1, 0


@njit(cache=True)
def _position(t, bid, ask, i, arrival, origin, plan, latency, fee, gap, row):
    side, target, stop = plan[0], plan[3], plan[4]
    hard_end = arrival + int(round(plan[5] * NS))
    grace = int(round(plan[6] * NS))
    extra = plan[7]
    entry = ask[i] if side == 1 else bid[i]
    row[1] = (arrival - origin) / NS
    row[7] = entry
    row[9] = arrival - origin
    clock = arrival
    exit_clock = hard_end
    exit_reason = 7
    pending = False
    breach = -1
    mae = 0.0
    mfe = 0.0
    giveback = 0.0
    while True:
        mark = bid[i] if side == 1 else ask[i]
        pnl = (mark - entry) * side
        mae = max(mae, -pnl)
        mfe = max(mfe, pnl)
        giveback = max(giveback, mfe - pnl)
        if clock < exit_clock and not pending:
            reason = -1
            if side * (mark - target) >= 0:
                reason = 3
            else:
                penetration = side * (stop - mark)
                if penetration < 0:
                    breach = -1
                else:
                    if breach < 0:
                        breach = clock
                    if grace == 0:
                        reason = 4
                    elif extra > 0 and penetration + 1e-10 >= extra:
                        reason = 6
                    elif clock >= breach + grace:
                        reason = 5
            if reason >= 0:
                pending = True
                if clock + latency < hard_end:
                    exit_clock = clock + latency
                    exit_reason = reason
        if clock == exit_clock:
            row[0] = 1
            row[2] = (clock - arrival) / NS
            row[3] = pnl - fee
            row[4] = mae
            row[5] = mfe
            row[6] = giveback
            row[8] = mark
            row[10] = clock - origin
            row[11] = exit_reason
            return
        next_clock = exit_clock
        if not pending and breach >= 0:
            next_clock = min(next_clock, breach + grace)
        if i + 1 < t.size:
            next_clock = min(next_clock, t[i + 1])
        i, err = _advance(t, bid, ask, i, next_clock, gap)
        if err >= 0:
            row[0] = 2
            row[11] = err
            return
        clock = next_clock


@njit(cache=True)
def _run(t, bid, ask, origin, plans, ttl, latency, fee, gap):
    rows = np.full((plans.shape[0], 12), np.nan)
    anchor = np.searchsorted(t, origin, side="right") - 1
    error = -1
    if anchor < 0:
        error = 11
    elif origin > t[-1]:
        error = 9
    elif origin - t[anchor] > gap:
        error = 8
    elif _bad_quote(bid, ask, anchor):
        error = 10
    if error >= 0:
        rows[:, 0] = 2
        rows[:, 11] = error
        return rows

    # Exit policies with identical entry contracts share exactly one fill.
    entries = np.empty((plans.shape[0], 4), dtype=np.int64)
    for p in range(plans.shape[0]):
        match = -1
        for prev in range(p):
            if (plans[p, 0] == plans[prev, 0] and plans[p, 1] == plans[prev, 1]
                    and plans[p, 2] == plans[prev, 2]):
                match = prev
                break
        if match >= 0:
            entries[p] = entries[match]
        else:
            status, reason, idx, arrival = _entry(
                t, bid, ask, anchor, origin, plans[p], ttl, latency, gap)
            entries[p, 0] = status
            entries[p, 1] = reason
            entries[p, 2] = idx
            entries[p, 3] = arrival
        status, reason, idx, arrival = entries[p]
        if status != 1:
            rows[p, 0] = status
            rows[p, 11] = reason
        else:
            _position(t, bid, ask, idx, arrival, origin, plans[p], latency, fee,
                      gap, rows[p])
    return rows


def validate_tape(ts_ns, bid, ask):
    """Call once per day. Invalid BBO rows are retained as support breaks."""
    if (ts_ns.dtype != np.int64 or ts_ns.ndim != 1 or not ts_ns.size or
            bid.shape != ts_ns.shape or ask.shape != ts_ns.shape or
            np.any(ts_ns[1:] < ts_ns[:-1])):
        raise ValueError("Expected chronologically sorted int64 times and aligned native bid/ask")


def run_plans(ts_ns, bid, ask, decision_ns, plans, entry_ttl_s=120.,
              latency_ms=100., fee=.30, max_gap_s=5.):
    """Replay alternative flat-start plans. Validate the tape once before looping.

    MFE/MAE and peak-to-later-mark giveback include spread and all in-flight
    observations; they exclude the fixed fee. No-fill and unknown payoffs are
    NaN, allowing callers to distinguish inactivity from censored exposure.
    A positive grace enables a resettable stop timer and an optional parallel
    emergency exit at extra_adverse beyond the frozen stop (0 disables it).
    """
    plans = np.asarray(plans, dtype=np.float64)
    if (plans.ndim != 2 or plans.shape[1] != len(PLAN_COLUMNS)
            or not np.isfinite(plans).all()
            or not np.isin(plans[:, 0], (-1, 1)).all()
            or np.any(plans[:, 2] < 0) or np.any(plans[:, 6:] < 0)
            or np.any(plans[:, 5] <= 0) or np.any(plans[:, 5] > 540)
            or np.any((plans[:, 3] - plans[:, 1]) * plans[:, 0] <= 0)
            or np.any((plans[:, 1] - plans[:, 4]) * plans[:, 0] <= 0)):
        raise ValueError("Invalid oracle plan: side, entry/target/stop geometry, horizon or risk")
    settings = (entry_ttl_s, latency_ms, fee, max_gap_s)
    if not np.isfinite(settings).all() or min(settings) < 0 or max_gap_s <= 0:
        raise ValueError("Invalid timing or cost setting")
    if ts_ns.dtype != np.int64 or bid.shape != ts_ns.shape or ask.shape != ts_ns.shape:
        raise ValueError("Expected aligned native BBO and int64 nanoseconds")
    return _run(ts_ns, bid, ask, np.int64(decision_ns), plans,
                int(round(entry_ttl_s * NS)), int(round(latency_ms * 1e6)),
                float(fee), int(round(max_gap_s * NS)))
