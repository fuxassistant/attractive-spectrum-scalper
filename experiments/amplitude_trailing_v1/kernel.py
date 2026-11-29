"""Paired causal exit policies evaluated from an identical native GC fill.

Long liquidation marks use bid; short marks use ask. The net liquidation mark
includes one full round-trip fee. One stop amendment may be in flight at a
time. The incumbent stop is monitored until a feasible amendment arrives.
Both stops submit a market order after breach; the stop level is never a fill
price. The scheduled timeout closes at entry + horizon, including latency.
"""
import numpy as np
from numba import njit

from experiments.amplitude_oracle_v1 import kernel as base

NS = base.NS
VARIANT_COLUMNS = ("grace_s", "extra_adverse", "activation_R", "trail_R",
                   "breakeven_R", "min_age_s")
RESULT_COLUMNS = base.RESULT_COLUMNS + (
    "activated", "activation_offset_ns", "stop_at_exit", "stop_updates",
)
STATUS_NAMES = dict(base.STATUS_NAMES)
REASON_NAMES = {**base.REASON_NAMES, 12: "TRAILING_STOP",
                13: "TRAILING_GRACE_TIMER", 14: "TRAILING_EXTRA_ADVERSE"}


@njit(cache=True)
def _proposal(signed_mark, signed_entry, incumbent, width, floor_net, tick, fee):
    """Protect at least the requested floor when a full tradable tick remains."""
    max_tick = np.floor((signed_mark - tick) / tick + 1e-8)
    wanted = np.ceil((signed_mark - width) / tick - 1e-8)
    if np.isfinite(floor_net):
        floor_tick = np.ceil((signed_entry + fee + floor_net) / tick - 1e-8)
        if floor_tick > max_tick:
            return np.nan
        wanted = max(wanted, floor_tick)
    proposed = min(wanted, max_tick) * tick
    if proposed <= incumbent + 1e-9:
        return np.nan
    return proposed


@njit(cache=True)
def _simulate(t, bid, ask, idx, origin, arrival, side, entry, target, stop,
              horizon_ns, risk, variant, latency, fee, gap, tick, row):
    grace_ns = int(round(variant[0] * NS))
    extra = variant[1]
    activate_net, trail_width, floor_net = variant[2:5] * risk
    first_decision = arrival + int(round(variant[5] * NS))
    exit_clock = hard_end = arrival + horizon_ns
    clock = arrival
    signed_stop = side * stop
    signed_target = side * target
    signed_entry = side * entry
    row[1] = (arrival-origin) / NS
    row[7] = entry
    row[9] = arrival-origin
    submit_exit = False
    reason = 7
    amend_at = -1
    new_stop = np.nan
    breach_at = activation = -1
    changes = 0
    mae = mfe = giveback = 0.
    while True:
        mark = bid[idx] if side == 1 else ask[idx]
        signed_mark = side * mark
        gross = signed_mark - signed_entry
        mae = max(mae, -gross)
        mfe = max(mfe, gross)
        giveback = max(giveback, mfe-gross)
        if not submit_exit and clock < hard_end:
            trigger = -1
            if signed_mark >= signed_target:
                trigger = 3
            else:
                penetration = signed_stop - signed_mark
                # Only ratchets use rounded tick arithmetic. Preserve exact
                # native comparison against the frozen source stop beforehand.
                tolerance = 1e-9 if changes else 0.
                if penetration < -tolerance:
                    breach_at = -1
                else:
                    if breach_at < 0:
                        breach_at = clock
                    if grace_ns == 0:
                        trigger = 12 if changes else 4
                    elif extra > 0 and penetration + 1e-10 >= extra:
                        trigger = 14 if changes else 6
                    elif clock >= breach_at + grace_ns:
                        trigger = 13 if changes else 5
            if trigger >= 0:
                submit_exit = True
                amend_at = -1
                if clock + latency < hard_end:
                    exit_clock = clock + latency
                    reason = trigger
        if clock == exit_clock:
            row[0] = 1
            row[2] = (clock-arrival)/NS
            row[3] = gross-fee
            row[4], row[5], row[6] = mae, mfe, giveback
            row[8] = mark
            row[10], row[11] = clock-origin, reason
            row[12] = int(changes > 0)
            row[13] = activation-origin if changes > 0 else -1
            row[14], row[15] = side*signed_stop, changes
            return
        if not submit_exit:
            if clock == amend_at:
                # An amendment stale at arrival is rejected; the incumbent
                # remains live and its breach timer continues uninterrupted.
                if breach_at < 0 and signed_mark-new_stop >= tick - 1e-9:
                    signed_stop = new_stop
                    changes += 1
                    if changes == 1:
                        activation = clock
                amend_at = -1
            may_tighten = (breach_at < 0 and amend_at < 0 and clock >= first_decision
                           and (changes > 0 or gross-fee+1e-9 >= activate_net))
            if may_tighten:
                candidate = _proposal(signed_mark, signed_entry, signed_stop,
                                      trail_width, floor_net, tick, fee)
                if np.isfinite(candidate):
                    if latency:
                        amend_at = clock + latency
                        new_stop = candidate
                    else:
                        signed_stop = candidate
                        changes += 1
                        if changes == 1:
                            activation = clock
        nxt = exit_clock
        if not submit_exit:
            if amend_at > clock:
                nxt = min(nxt, amend_at)
            if first_decision > clock:
                nxt = min(nxt, first_decision)
            if breach_at >= 0:
                nxt = min(nxt, breach_at+grace_ns)
        if idx+1 < t.size:
            nxt = min(nxt, t[idx+1])
        idx, err = base._advance(t, bid, ask, idx, nxt, gap)
        if err >= 0:
            row[0], row[11] = 2, err
            return
        clock = nxt


@njit(cache=True)
def _batch(t, bid, ask, origin, offset, side, entry, target, stop, horizon,
           risk, variants, latency, fee, gap, tick):
    out = np.full((len(variants), 16), np.nan)
    arrival = origin + offset
    i = np.searchsorted(t, arrival, side="right")-1
    err = -1
    if i < 0:
        err = 11
    elif arrival > t[-1]:
        err = 9
    elif arrival - t[i] > gap:
        err = 8
    elif base._bad_quote(bid, ask, i):
        err = 10
    if err >= 0:
        out[:, 0], out[:, 11] = 2, err
        return out
    paid = ask[i] if side == 1 else bid[i]
    if abs(paid-entry) > 1e-7:
        raise ValueError("Fixed entry price disagrees with the native executable quote")
    for j in range(len(variants)):
        v = variants[j]
        row = out[j]
        if v[2] < 0:
            plan = np.array([side, entry, 0., target, stop, horizon, v[0], v[1]])
            base._position(t, bid, ask, i, arrival, origin, plan, latency, fee, gap, row)
            if row[0] == 1:
                row[12], row[13], row[14], row[15] = 0, -1, stop, 0
        else:
            _simulate(t, bid, ask, i, origin, arrival, side, paid, target, stop,
                      int(round(horizon*NS)), risk, v, latency, fee, gap, tick, row)
    return out


def run_exits(ts_ns, bid, ask, decision_ns, entry_offset_ns, side, entry_price,
              target_price, stop_price, horizon_s, risk_unit, variants,
              latency_ms=100., fee=.30, max_gap_s=5., tick=.10):
    """Evaluate all variants conditional on the supplied, already known fill.

    Supply the single supported segment containing the fill. Upstream admission
    and no-entry rows are kept by the caller. activation_R=-1 disables trailing;
    a NaN breakeven_R disables the additional net floor. min_age_s is measured
    from entry. E.g. for two equally spaced management clocks beginning 10s
    after fill, set min_age_s=20. The initial amendment then requires a CURRENT
    net mark qualifying at or after 20s and can take effect after venue latency.
    A finite floor may not exceed the feasible stop one tick behind the mark.
    A missing/censored exit has no terminal trailing summary. Offsets in ns are
    relative to the origin, including activation_offset_ns (-1 when inactive).
    """
    v = np.asarray(variants,dtype=np.float64)
    if (v.ndim != 2 or v.shape[1] != len(VARIANT_COLUMNS)
            or not np.isfinite(v[:,[0,1,2,3,5]]).all()
            or np.any(v[:,[0,1,3,5]] < 0) or np.any(np.isinf(v[:,4]))
            or np.any((v[:,2] < 0) & (v[:,2] != -1))
            or np.any((v[:,2] >= 0) & (v[:,3] <= 0))):
        raise ValueError("Invalid stop management variants")
    values = [entry_price,target_price,stop_price,horizon_s,risk_unit,latency_ms,fee,max_gap_s,tick]
    if (not np.isfinite(values).all() or side not in (-1,1) or min(values[:3]) <= 0
            or side*(target_price-stop_price) <= 0 or not 0 < horizon_s <= 540
            or risk_unit <= 0 or tick <= 0 or max_gap_s <= 0 or fee < 0 or latency_ms < 0
            or entry_offset_ns < 0 or int(entry_offset_ns) != entry_offset_ns):
        raise ValueError("Invalid fixed-entry contract, risk or timing")
    if ts_ns.dtype != np.int64 or bid.shape != ts_ns.shape or ask.shape != ts_ns.shape:
        raise ValueError("Expected aligned native BBO and int64 nanoseconds")
    return _batch(ts_ns,bid,ask,np.int64(decision_ns),np.int64(entry_offset_ns),int(side),
                  float(entry_price),float(target_price),float(stop_price),float(horizon_s),
                  float(risk_unit),v,int(round(latency_ms*1e6)),float(fee),
                  int(round(max_gap_s*NS)),float(tick))
