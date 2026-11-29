"""Time to the first executable barrier, using earlier, right-censored routes."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


def km_median(elapsed, event):
    """Return infinity when observed survival never falls to one half."""
    frame = pd.DataFrame({"elapsed": elapsed, "event": event}).dropna()
    if (frame.elapsed < 0).any():
        raise ValueError("negative route duration")
    risk = len(frame)
    survival = 1.0
    for time, group in frame.groupby("elapsed", sort=True):
        survival *= 1 - group.event.sum() / risk
        if survival <= .5 + 1e-12:
            return float(time)
        risk -= len(group)
    return np.inf


def geometry_units(side, executable_quote, target, stop, minute_range):
    gain = side * (target - executable_quote)
    risk = side * (executable_quote - stop)
    if not all(np.isfinite([gain, risk, minute_range])) or min(gain, risk, minute_range) <= 0:
        return np.nan
    return np.sqrt(gain * risk) / minute_range


def retain_position(side, paid, edge, bid, ask):
    mark = bid if side == 1 else ask
    return side * (mark - paid) >= 0 and side * (mark - edge) > 0


@dataclass
class ResolutionClock:
    boundaries: np.ndarray
    global_s: float
    local_s: dict
    support: dict

    @classmethod
    def fit(cls, history):
        if history.empty:
            return cls(np.array([]), np.inf, {}, {})
        total = km_median(history.elapsed_s, history.event)
        local = history[np.isfinite(history.units)].copy()
        if local.empty:
            return cls(np.array([]), total, {}, {})
        cuts = np.unique(np.quantile(local.units, [.25,.5,.75]))
        groups = np.searchsorted(cuts, local.units, side="right")
        estimates, counts = {}, {}
        for idx, frame in local.groupby(groups):
            counts[int(idx)] = (len(frame), frame.day.nunique())
            if len(frame) >= 20 and frame.day.nunique() >= 5:
                estimates[int(idx)] = km_median(frame.elapsed_s, frame.event)
        return cls(cuts, total, estimates, counts)

    def estimate(self, units):
        idx = int(self.boundaries.searchsorted(units, side="right"))
        if np.isfinite(units) and idx in self.local_s:
            return self.local_s[idx], f"group_{idx}"
        return self.global_s, "global"
