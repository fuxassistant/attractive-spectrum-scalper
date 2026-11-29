"""Native GC, normalized to one ounce. USD/oz price barriers use liquidation BBO."""
import numpy as np
from numba import njit

from experiments.landmark_level_routes.paths import LAT, NS, index_at


@njit
def accepted_attempts(clock, signed_distance, opened, end):
    """Emit at confirmation. Re-arm only upon a two-dollar return inside."""
    episodes = []
    active = accepted = False
    touch = held = -1
    ordinal = 0
    for i in range(len(clock) + 1):
        now = end if i == len(clock) else max(opened, clock[i])
        if active and not accepted and held >= 0 and held + 30*NS < now:
            episodes.append((touch, held + 30*NS, ordinal))
            accepted = True
        if i == len(clock):
            break
        z = signed_distance[i]
        if not active and z >= .5 - 1e-8:
            active, accepted = True, False
            touch, held = now, -1
            ordinal += 1
        if active and not accepted:
            if z < 1 - 1e-8:
                held = -1
            elif held < 0:
                held = now
            elif now - held >= 30*NS:
                episodes.append((touch, now, ordinal))
                accepted = True
        if active and z <= -2 + 1e-8:
            active = False
            held = -1
    return episodes


@njit
def _simulate(raw, clock, bid, ask, segment, signal, side, deadline,
              absolute_take, absolute_stop, take_distance, stop_distance, trail_gap):
    arrival = signal + LAT
    ix = index_at(raw, clock, segment, arrival)
    at = index_at(raw, clock, segment, signal)
    if arrival >= deadline:
        return 0, -1, np.nan, -1, -1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    if ix < 0 or at < 0 or segment[ix] != segment[at]:
        return -1, -1, np.nan, -1, -1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    entry = (ask[ix] if side > 0 else bid[ix]) / 10.
    target = absolute_take if np.isfinite(absolute_take) else entry + side * take_distance
    stop = absolute_stop if np.isfinite(absolute_stop) else entry - side * stop_distance
    initial_stop = stop
    risk = max(0., side * (entry - initial_stop))
    mfe = mae = 0.
    trigger, reason = deadline, 3
    for j in range(ix, np.searchsorted(clock, deadline, 'left')):
        if segment[j] != segment[ix]:
            return -2, arrival, entry, -1, -1, np.nan, target, initial_stop, stop, mfe, mae
        liquid = (bid[j] if side > 0 else ask[j]) / 10.
        gain = (liquid - entry) * side
        mfe = max(mfe, gain)
        mae = max(mae, -gain)
        if side * (liquid-stop) <= 1e-8:
            trigger, reason = max(arrival, clock[j]), 4 if side*(stop-initial_stop)>1e-8 else 2
            break
        if side * (liquid-target) >= -1e-8:
            trigger, reason = max(arrival, clock[j]), 1
            break
        if np.isfinite(trail_gap) and mfe >= risk:
            # Lock breakeven at one initial risk; follow a running liquidation peak.
            stop = entry + side * max(0., mfe - trail_gap, (stop-entry)*side)
    due = trigger + LAT
    out = index_at(raw, clock, segment, due)
    if out < ix or segment[out] != segment[ix]:
        return -2, arrival, entry, trigger, -1, np.nan, target, initial_stop, stop, mfe, mae
    px = (bid[out] if side > 0 else ask[out]) / 10.
    # Includes the transit between exit request and its fill.
    first_pending = max(ix, np.searchsorted(clock, trigger, 'left'))
    for j in range(first_pending, out+1):
        gain = side * ((bid[j] if side>0 else ask[j])/10. - entry)
        mfe = max(mfe, gain)
        mae = max(mae, -gain)
    return reason, arrival, entry, trigger, due, px, target, initial_stop, stop, mfe, mae


def evaluate_arm(tape, signal_ns, side, deadline_ns, *, target=None, stop=None,
                 take_distance=4., stop_distance=2., trail_gap=None):
    """Absolute target/stop override fill-relative distances; None trail disables it."""
    val = _simulate(*tape, int(signal_ns), int(side), int(deadline_ns),
                    np.nan if target is None else float(target), np.nan if stop is None else float(stop),
                    float(take_distance), float(stop_distance), np.nan if trail_gap is None else float(trail_gap))
    reason, arrival, entry, trigger, due, px, take, first_stop, last_stop, mfe, mae = val
    labels = {0:'NO_TIME', -1:'ENTRY_GAP', -2:'GAP', 1:'TAKE', 2:'STOP', 3:'TIME', 4:'TRAIL'}
    return dict(entry_ns=int(arrival), entry_px=entry, trigger_ns=int(trigger), exit_ns=int(due),
                exit_px=px, pnl=(px-entry)*side, known=reason>0, status=labels[reason],
                take_px=take if np.isfinite(take) else np.nan, stop_px=first_stop, final_stop_px=last_stop,
                deadline_ns=int(deadline_ns), mfe=mfe, mae=mae)
