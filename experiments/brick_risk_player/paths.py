"""All integer prices here are exchange ticks of 0.10 USD per oz."""
import numpy as np
from numba import njit

NS = 10**9
LAT = NS // 10
SCALES = (50, 100, 200, 500)
ARMS = ("trail2", "trail4", "trail8", "renko4")
TARGETS = (10, 40, 80)


def brick_clock(t, cumulative, entry, limit, count):
    start, end = t.searchsorted([entry, limit], "right")
    base = cumulative[start-1] if start else 0
    k = cumulative.searchsorted(base+count)
    if k < end:
        return int(t[k]), int(cumulative[k]-base)
    return int(limit), int(cumulative[end-1]-base) if end else 0


@njit(cache=True)
def profiles(t, liq, first, ends, paid, side):
    state = np.full(17, -1, np.int64)
    peak = low = dd = 0
    out = np.empty((len(ends), len(state)), np.int64)
    j = first
    for k in np.argsort(ends):
        for i in range(j, ends[k]+1):
            value = side*(liq[i]-paid)
            peak, low = max(peak, value), min(low, value)
            dd = max(dd, peak-value)
            state[:4] = (peak, -low, dd, value)
            if state[16] < 0 and value <= -40:
                state[16] = t[i]
            for n, target in enumerate(TARGETS):
                c = 4+4*n
                if state[c] < 0 and value >= target:
                    state[c], state[c+1], state[c+2], state[c+3] = t[i], -low, dd, value
        j = ends[k]+1
        out[k] = state
    return out


def oracle(t, liq, first, last, paid, side):
    return profiles(t, liq, first, np.array([last]), paid, side)[0]


@njit(cache=True)
def trail(t, liq, start, last, paid, deadline, side, risk, renko, bt, direction, batch):
    floor, peak, armed, adverse = -risk, 0, False, 0
    k = np.searchsorted(bt, t[start], side="right")
    for i in range(start, last+1):
        value = side*(liq[i]-paid)
        peak = max(peak, value)
        if value <= floor:
            return t[i], 2 if armed else 1
        if peak >= 10:
            floor = max(floor, -20)
        if peak >= 20:
            just_armed = not armed
            armed = True
            floor = max(floor, 0 if renko else peak-20)
            if renko:
                if just_armed:
                    k = np.searchsorted(bt, t[i], side="right")
                while k < len(bt) and bt[k] <= t[i]:
                    adverse = adverse+batch[k] if direction[k] == -side else 0
                    if adverse >= 2:
                        return bt[k], 3
                    k += 1
    return deadline, 4


@njit(cache=True)
def excursions(liq, first, last, paid, side):
    peak = low = dd = 0
    for i in range(first, last+1):
        v = side*(liq[i]-paid)
        peak, low = max(peak, v), min(low, v)
        dd = max(dd, peak-v)
    return low/10, peak/10, dd/10
