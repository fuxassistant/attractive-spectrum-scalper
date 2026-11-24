"""Price-clock bricks and executed-volume features on one continuous supported segment.

The caller splits observations at session boundaries, instrument rolls and gaps.
All times are integer publication/receipt nanoseconds on the same clock. Input
midpoints are integer nano-USD/oz. The grid starts at the first observed quote.
"""
import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def _crossings(mid, step, reversal_steps):
    """Each tuple describes ALL chart bricks printed at one observed quote."""
    close = mid[0]
    previous = 0
    rows = []
    for i in range(1, len(mid)):
        delta = mid[i] - close
        steps = abs(delta) // step
        if steps == 0:
            continue
        direction = 1 if delta > 0 else -1
        reversing = previous == -direction
        skip = reversal_steps - 1 if reversing else 0
        if steps <= skip:
            continue
        opening = close + direction * skip * step
        close += direction * steps * step
        rows.append((i, opening, close, direction, previous, steps - skip))
        previous = direction
    # Open remainder is a measurement only; never a confirmed chart brick.
    rows.append((len(mid) - 1, close, mid[-1], 0, previous, 0))
    return rows


def _integer_vector(a, name):
    v = np.asarray(a)
    if v.ndim != 1 or (v.size and v.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if v.dtype.kind == "u" and v.size and v.max() > np.iinfo(np.int64).max:
        raise ValueError(f"{name} exceeds int64")
    return v.astype("int64", copy=False)


def _ratio(num, den):
    return np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)


def build_bricks(quote_ns, mid_nano, trade_ns, trade_qty, trade_side, *,
                 step_nano=1_000_000_000, reversal_steps=2, tick_nano=100_000_000,
                 end_ns=None):
    """Measure effort on actual inter-print paths; always return a final partial.

    Input is one nonempty continuous quote segment, with signed aggressor sides
    +1/-1/0 (unknown). Trades in (first quote, end_ns] contribute once; trades
    outside that interval are ignored. Ties use the last quote at that timestamp
    and all trades received through it. end_ns defaults to the last quote; a
    later explicit endpoint must still have continuous feed support.

    Conventional Renko reversal takes two steps from the previous brick close,
    with the first new body starting at the preceding brick open. Set
    reversal_steps=1 for symmetric close-to-close dollar steps. If one quote
    crosses multiple levels there is one physical effort interval and one
    output row with batch_size > 1. The intervening prints have no individually
    observed volume. Actual movement includes overshoot and uses observed mid
    at both boundaries. Geometric open_px/close_px are chart coordinates.

    Early/late partition elapsed time at its midpoint, first half inclusive at
    the split. These retrospective subintervals become available together at
    the row's end. A partial row can be computed by passing a causal prefix.
    """
    qt = _integer_vector(quote_ns, "quote_ns")
    mid = _integer_vector(mid_nano, "mid_nano")
    tt = _integer_vector(trade_ns, "trade_ns")
    qty = _integer_vector(trade_qty, "trade_qty")
    side = _integer_vector(trade_side, "trade_side")
    if len(qt) == 0 or len(mid) != len(qt):
        raise ValueError("A segment requires matching nonempty quote times and midpoints")
    if len(tt) != len(qty) or len(tt) != len(side):
        raise ValueError("Trade times, quantities and sides must align")
    if (qt[1:] < qt[:-1]).any() or (tt[1:] < tt[:-1]).any():
        raise ValueError("Observation times must be nondecreasing")
    if (qty <= 0).any() or ((side < -1) | (side > 1)).any():
        raise ValueError("Expected positive contract sizes and sides in {-1,0,+1}")
    for name, value in (("step_nano", step_nano), ("tick_nano", tick_nano)):
        if not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if reversal_steps not in (1, 2):
        raise ValueError("reversal_steps must be 1 or 2")
    if end_ns is None:
        end_ns = qt[-1]
    if not isinstance(end_ns, (int, np.integer)) or end_ns < qt[-1]:
        raise ValueError("end_ns must be at or after the final input quote")
    if (qt[1:] == qt[:-1]).any():
        last = np.r_[qt[1:] != qt[:-1], True]
        qt, mid = qt[last], mid[last]

    idx, opens, closes, directions, prior, batches = np.asarray(
        _crossings(mid, step_nano, int(reversal_steps)), dtype="int64").T
    previous = np.r_[0, idx[:-1]]
    start = qt[previous]
    end = qt[idx]
    end[-1] = end_ns
    center = start + (end - start) // 2
    center_idx = qt.searchsorted(center, side="right") - 1

    first_trade = tt.searchsorted(start, side="right")
    mid_trade = tt.searchsorted(center, side="right")
    last_trade = tt.searchsorted(end, side="right")
    first_mid, last_mid = mid[previous], mid[idx]
    progress = (last_mid - first_mid) / tick_nano
    early_progress = (mid[center_idx] - first_mid) / tick_nano
    path = np.r_[0., np.cumsum(np.abs(np.diff(mid)) / tick_nano)]
    traversed = path[idx] - path[previous]
    elapsed = (end - start) / 1e9
    d = dict(start_ns=start, end_ns=end, complete=batches > 0, batch_size=batches,
             direction=directions, prior_direction=prior, anchor_px=mid[0] / 1e9,
             open_px=opens / 1e9, close_px=closes / 1e9, first_mid=first_mid / 1e9,
             last_mid=last_mid / 1e9, duration_s=elapsed, progress_ticks=progress,
             path_ticks=traversed, early_progress_ticks=early_progress,
             late_progress_ticks=progress-early_progress, trade_count=last_trade-first_trade)
    for code, name in ((1,"buy"),(-1,"sell"),(0,"unknown")):
        cum = np.r_[0, np.cumsum(np.where(side == code, qty, 0), dtype="int64")]
        d[name] = cum[last_trade] - cum[first_trade]
        d["early_" + name] = cum[mid_trade] - cum[first_trade]
        d["late_" + name] = cum[last_trade] - cum[mid_trade]
    for prefix in ("", "early_", "late_"):
        buy, sell, unknown = (d[prefix+k] for k in ("buy","sell","unknown"))
        volume = buy + sell + unknown
        d[prefix+"volume"] = volume
        d[prefix+"imbalance"] = _ratio(buy-sell, volume)
    volume = d["volume"]
    d["flow_change"] = d["late_imbalance"] - d["early_imbalance"]
    d["ticks_per_100_contracts"] = _ratio(100*progress, volume)
    d["contracts_per_net_tick"] = _ratio(volume, np.abs(progress))
    d["path_per_100_contracts"] = _ratio(100*traversed, volume)
    d["contracts_per_traversed_tick"] = _ratio(volume, traversed)
    d["contracts_per_second"] = _ratio(volume, elapsed)
    d["early_ticks_per_100_contracts"] = _ratio(100*early_progress, d["early_volume"])
    d["late_ticks_per_100_contracts"] = _ratio(100*(progress-early_progress), d["late_volume"])
    return pd.DataFrame(d)
