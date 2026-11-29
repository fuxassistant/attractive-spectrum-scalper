"""Frozen opening actions and their native publication-clock consequences.

The clean research game marks both directions on bid, anchored at the last
supported publication at the origin. It has no spread, fees, or latency and
must not be described as executable account equity. R=max(1, amplitude/2),
rounded upward to the .10 USD/oz tick. The four actions combine the known leg
direction/opposite direction with take=1R/2R, stop=1R, deadline=t0+300s.

The full 300s shadow path continues after an action's exit. Its position-value
bands are fixed at issuance. Clock TIMEOUT wins a tie with a quote exactly at
the deadline; that quote still contributes to the full-H shadow description.
Any support loss makes that full-H description UNKNOWN, even after an early
known action exit. Unknown actions are retained, never turned into zero PnL.

The separate economic scenario buys ask/sells bid, with 100ms request latency
and 2s fill timeout. Each fill uses the first publication STRICTLY AFTER its
latency deadline. Stop/take tests use executable gross liquidation value from
the executed entry, before the .30 USD/oz roundtrip fee. Actual overshoot is
retained. Both scenarios share frozen R, H and take multiples, but economic
spread/latency can change which barrier triggers. This is a new replay, not a
fee subtraction from the clean action. Taker depth/impact are not simulated.

First-passage probabilities have seven states: TAKE in (<=60, <=180, <300)
seconds, STOP in those three bins, TIMEOUT. UNKNOWN has index -1. All full-H
clean labels mature at t0+300s. Economic feedback additionally waits until
the actual exit publication (or the no-fill determination) is available.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_CEILING

import numpy as np
from numba import njit

NS = 1_000_000_000
TICK_NANO = 100_000_000
HORIZON_SECONDS = 300
MAX_GAP_NS = 30 * NS
LATENCY_NS = 100_000_000
PENDING_NS = 2 * NS
FEE_PER_OZ = .30
ACTIONS = ("continuation_1r", "continuation_2r", "counter_1r", "counter_2r")
EVENTS = ("UNKNOWN", "TAKE", "STOP", "TIMEOUT")
STATUSES = ("INELIGIBLE", "EMPTY", "CENSORED", "COMPLETE")
ECONOMIC_REASONS = ("ORIGIN", "ENTRY_TIMEOUT", "SUPPORT", "TAKE", "STOP", "TIMEOUT", "EXIT_TIMEOUT", "COVERAGE")


def quote_arrays(quotes):
    """Return (publication_ns,bid_nano,ask_nano,good,epoch), preserving order."""
    for name in ("available_ns", "bid_nano", "ask_nano", "epoch"):
        if quotes[name].dtype.kind not in "iu":
            raise TypeError(f"{name} must be an exact integer column")
    t = quotes.available_ns.to_numpy(np.int64)
    if not len(t) or np.any(t[1:] < t[:-1]):
        raise ValueError("Nonempty monotone publication clock required")
    if "t_ns" in quotes:
        if quotes.t_ns.dtype.kind not in "iu":
            raise TypeError("Source t_ns must be integer")
        if np.any(t < quotes.t_ns.to_numpy(np.int64)):
            raise ValueError("Publication cannot precede source time")
    bid = quotes.bid_nano.to_numpy(np.int64)
    ask = quotes.ask_nano.to_numpy(np.int64)
    epoch = quotes.epoch.to_numpy(np.int64)
    good = quotes.valid.to_numpy(bool) & (epoch >= 0) & (bid > 0) & (ask > bid)
    return t, bid, ask, good, epoch


def frozen_risk_nano(amplitude):
    """Upward rounding of the decimal amplitude, without float ceil artefacts."""
    value = Decimal(str(amplitude))
    if not value.is_finite() or value <= 0:
        raise ValueError("Finite positive causal amplitude required")
    risk = max(Decimal("1.0"), value / 2)
    ticks = int((risk / Decimal("0.1")).to_integral_value(rounding=ROUND_CEILING))
    nano = ticks * TICK_NANO
    if nano > np.iinfo(np.int64).max // 4:
        raise ValueError("Risk exceeds supported integer range")
    return nano


@njit(cache=True)
def _supported(j, t, good, epoch, token):
    return good[j] and epoch[j] == token and (j == 0 or t[j] - t[j - 1] <= MAX_GAP_NS)


@njit(cache=True)
def _clean(t, bid, good, epoch, origin, risk, leg_side, coverage):
    # path floats: terminal, MFE, signed MAE, underwater fraction, returned,
    # retained; first passage seconds: +.5,+1,+2,-.5,-1,-2.
    metrics = np.full((2, 12), np.nan)
    # action ints: complete, event (1 TAKE/2 STOP/3 TIMEOUT), exit ns.
    actions = np.full((4, 3), -1, np.int64)
    rewards = np.full(4, np.nan)
    d = np.searchsorted(t, origin, side="right") - 1
    deadline = origin + HORIZON_SECONDS * NS
    if d < 0 or origin >= coverage or not good[d] or origin - t[d] > MAX_GAP_NS:
        return False, False, metrics, actions, rewards
    p0 = bid[d]
    token = epoch[d]
    last = d
    last_time = origin
    last_value = np.zeros(2, np.int64)
    high = np.zeros(2, np.int64)
    low = np.zeros(2, np.int64)
    underwater = np.zeros(2, np.int64)
    passage = np.full((2, 6), -1, np.int64)
    returned = np.zeros(2, np.bool_)
    supported = True
    for j in range(d + 1, len(t)):
        if t[j] > deadline:
            break
        if not _supported(j, t, good, epoch, token):
            supported = False
            break
        for k in range(2):
            side = leg_side if k == 0 else -leg_side
            if last_value[k] < 0:
                underwater[k] += t[j] - last_time
            value = side * (bid[j] - p0)
            high[k] = max(high[k], value)
            low[k] = min(low[k], value)
            # Returning at a later publication counts, including equal clocks.
            if passage[k, 1] >= 0 and value <= 0:
                returned[k] = True
            if passage[k, 0] < 0 and 2 * value >= risk:
                passage[k, 0] = t[j] - origin
            if passage[k, 1] < 0 and value >= risk:
                passage[k, 1] = t[j] - origin
            if passage[k, 2] < 0 and value >= 2 * risk:
                passage[k, 2] = t[j] - origin
            if passage[k, 3] < 0 and -2 * value >= risk:
                passage[k, 3] = t[j] - origin
            if passage[k, 4] < 0 and -value >= risk:
                passage[k, 4] = t[j] - origin
            if passage[k, 5] < 0 and -value >= 2 * risk:
                passage[k, 5] = t[j] - origin
            for plan in range(2):
                a = 2 * k + plan
                if actions[a, 0] < 0 and t[j] < deadline:
                    event = 2 if value <= -risk else (1 if value >= (plan + 1) * risk else 0)
                    if event:
                        actions[a, 0] = 1
                        actions[a, 1] = event
                        actions[a, 2] = t[j]
                        rewards[a] = value / risk
            last_value[k] = value
        last_time = t[j]
        last = j
    known = supported and deadline < coverage and deadline - t[last] <= MAX_GAP_NS
    if known:
        for k in range(2):
            if last_value[k] < 0:
                underwater[k] += deadline - last_time
            metrics[k, 0] = last_value[k] / risk
            metrics[k, 1] = high[k] / risk
            metrics[k, 2] = low[k] / risk
            metrics[k, 3] = underwater[k] / (HORIZON_SECONDS * NS)
            metrics[k, 4] = (1. if returned[k] else 0.) if passage[k, 1] >= 0 else np.nan
            # Retention is conditional on +1R having been reached. Without
            # that event it is not a negative retention example.
            metrics[k, 5] = (1. if 2 * last_value[k] >= risk else 0.) if passage[k, 1] >= 0 else np.nan
            for b in range(6):
                metrics[k, 6 + b] = passage[k, b] / NS if passage[k, b] >= 0 else np.nan
            for plan in range(2):
                a = 2 * k + plan
                if actions[a, 0] < 0:
                    actions[a, 0] = 1
                    actions[a, 1] = 3
                    actions[a, 2] = deadline
                    rewards[a] = last_value[k] / risk
    return True, known, metrics, actions, rewards


@njit(cache=True)
def _gross(side, bid, ask, entry, now):
    return bid[now] - ask[entry] if side == 1 else bid[entry] - ask[now]


@njit(cache=True)
def _economic(t, bid, ask, good, epoch, origin, risk, side, take, coverage):
    # status, reason, entry, trigger, exit, information-available time; gross
    out = np.full(6, -1, np.int64)
    out[0] = 0
    out[1] = 0
    d = np.searchsorted(t, origin, side="right") - 1
    if d < 0 or origin >= coverage or not good[d] or origin - t[d] > MAX_GAP_NS:
        return out, np.nan
    token = epoch[d]
    e = np.searchsorted(t, origin + LATENCY_NS, side="right")
    entry_limit = origin + PENDING_NS
    scan = min(e, np.searchsorted(t, entry_limit, side="right") - 1)
    for j in range(d + 1, scan + 1):
        if not _supported(j, t, good, epoch, token):
            out[0] = 2
            out[1] = 2
            return out, np.nan
    if e == len(t) or t[e] > entry_limit:
        out[0] = 1 if coverage > entry_limit and entry_limit - t[scan] <= MAX_GAP_NS else 2
        out[1] = 1 if out[0] == 1 else 7
        out[5] = entry_limit
        return out, 0. if out[0] == 1 else np.nan
    out[2] = t[e]
    out[0] = 2
    out[1] = 7
    deadline = origin + HORIZON_SECONDS * NS
    request = -1
    last = e - 1
    for j in range(e, len(t)):
        if t[j] >= deadline:
            request = deadline
            out[1] = 5
            break
        if not _supported(j, t, good, epoch, token):
            out[1] = 2
            return out, np.nan
        last = j
        value = _gross(side, bid, ask, e, j)
        if value <= -risk or value >= take * risk:
            request = t[j]
            out[1] = 4 if value <= -risk else 3
            out[3] = t[j]
            break
    if request < 0 and coverage > deadline and last >= e and deadline - t[last] <= MAX_GAP_NS:
        request = deadline
        out[1] = 5
    if request < 0:
        return out, np.nan
    x = np.searchsorted(t, request + LATENCY_NS, side="right")
    exit_limit = request + PENDING_NS
    scan = min(x, np.searchsorted(t, exit_limit, side="right") - 1)
    for j in range(last + 1, scan + 1):
        if not _supported(j, t, good, epoch, token):
            out[1] = 2
            return out, np.nan
    if x == len(t) or t[x] > exit_limit:
        out[1] = 6 if coverage > exit_limit else 7
        return out, np.nan
    out[0] = 3
    out[4] = t[x]
    out[5] = t[x]
    return out, _gross(side, bid, ask, e, x) / NS


def evaluate_origin(arrays, origin, coverage_end_ns):
    """Four flat paired records; no future-derived admission or row deletion.

    Missing passage times are NaN (the threshold was not hit when the whole
    horizon is known). mae_R is signed <=0. Economic EMPTY has zero modeled
    reward, distinct from CENSORED. clean_status may be COMPLETE despite later
    full-H UNKNOWN; clean_action_event keeps that early action consequence.
    """
    for name, value in (("t_ns", origin["t_ns"]), ("coverage_end_ns", coverage_end_ns)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be an exact integer")
    side = origin["side"]
    if isinstance(side, (bool, np.bool_)) or side not in (-1, 1):
        raise ValueError("Known leg side must be -1 or +1")
    t, bid, ask, good, epoch = arrays
    risk = frozen_risk_nano(origin["amplitude"])
    start = int(origin["t_ns"])
    coverage = int(coverage_end_ns)
    if coverage <= int(t[-1]):
        raise ValueError("Exclusive source coverage must follow its last publication")
    eligible, known, metric, clean, reward = _clean(t, bid, good, epoch, start, risk, int(side), coverage)
    result = []
    for a, name in enumerate(ACTIONS):
        k, plan = divmod(a, 2)
        physical_side = int(side) if k == 0 else -int(side)
        econ, gross = _economic(t, bid, ask, good, epoch, start, risk, physical_side, plan + 1, coverage)
        status = int(econ[0])
        net = gross - FEE_PER_OZ if status == 3 else (0. if status == 1 else np.nan)
        completed = clean[a, 0] == 1
        event = int(clean[a, 1]) if completed else 0
        exit_ns = int(clean[a, 2]) if completed else -1
        seconds = (exit_ns - start) / NS if completed else np.nan
        time_bin = int(seconds > 60) + int(seconds > 180) if event in (1, 2) else -1
        state = (event - 1) * 3 + time_bin if event in (1, 2) else (6 if event == 3 else -1)
        row = dict(origin_id=origin.get("origin_id", ""), t_ns=start,
                   action_id=name, physical_side=physical_side,
                   risk_per_oz=risk / NS, risk_nano=int(risk), take_R=plan + 1,
                   stop_R=1, horizon=HORIZON_SECONDS, release_ns=start + HORIZON_SECONDS * NS,
                   origin_eligible=bool(eligible), full_horizon_known=bool(known),
                   clean_status="COMPLETE" if completed else ("CENSORED" if eligible else "INELIGIBLE"),
                   clean_action_event=EVENTS[event], clean_event=EVENTS[event] if known else "UNKNOWN",
                   clean_state_index=state if known else -1, clean_time_bin=time_bin if known else -1,
                   clean_reward_R=float(reward[a]), clean_reward_usd_oz=float(reward[a] * risk / NS),
                   clean_exit_ns=exit_ns, clean_event_seconds=float(seconds),
                   terminal_R=float(metric[k, 0]), mfe_R=float(metric[k, 1]), mae_R=float(metric[k, 2]),
                   time_underwater_fraction=float(metric[k, 3]),
                   gain1_reached=float(np.isfinite(metric[k, 7])) if known else np.nan,
                   return_through_zero_after_gain1=float(metric[k, 4]),
                   retention_after_gain1=float(metric[k, 5]),
                   economic_status=STATUSES[status], economic_reason=ECONOMIC_REASONS[int(econ[1])],
                   economic_reward_R=float(net * NS / risk), economic_reward_usd_oz=float(net),
                   economic_entry_ns=int(econ[2]), economic_trigger_ns=int(econ[3]),
                   economic_exit_ns=int(econ[4]), economic_available_ns=int(econ[5]),
                   economic_release_ns=max(start + HORIZON_SECONDS * NS, int(econ[5])) if status in (1, 3) else -1)
        for j, band in enumerate(("gain_05", "gain_1", "gain_2", "loss_05", "loss_1", "loss_2")):
            row["first_" + band + "_seconds"] = float(metric[k, 6 + j])
        result.append(row)
    return result
