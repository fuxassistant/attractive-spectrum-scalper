import numpy as np
from numba import njit


NS = 10**9
LAT = NS // 10


@njit(cache=True)
def first_visits(t, mid, seg, start, stop, now):
    finish = start + 1
    while finish < stop and seg[finish] == seg[start]:
        finish += 1
    prices = mid[start:finish]
    low, high = int(prices.min()) // 10 - 1, int(prices.max()) // 10 + 1
    first = np.full(high-low+1, -1, dtype=np.int64)
    for i in range(start, finish):
        value = mid[i]
        for level in range((value-10+9)//10, (value+10)//10 + 1):
            if first[level-low] == -1:
                first[level-low] = max(t[i], now)
    return low, first


@njit(cache=True)
def observe_route(t, mid, seg, start, stop, now, end, supported_end, center, side):
    # Prices are in twentieths of one dollar. Positive signed offsets are beyond the level.
    touch = reaction = accepted = retest = role = -1
    when_touch = when_reaction = when_accept = when_retest = -1
    held_since = -1
    dwell = changes = 0
    last_outer = -1
    previous = (mid[start] - center) * side
    for i in range(start, stop):
        if seg[i] != seg[start]:
            supported_end = False
            break
        stamp = max(now, t[i])
        z = (mid[i] - center) * side
        # The quote prevails between publications in a supported continuous epoch.
        # A quote stamped exactly at the timer is processed first.
        if accepted < 0 and held_since >= 0 and held_since + 30*NS < stamp:
            accepted, when_accept = 1, held_since + 30*NS
        if touch < 0:
            if previous < -10 and z > 10:
                touch = -2  # approach jumped the whole band
                break
            if abs(z) <= 10:
                touch, when_touch = 1, stamp
        if touch == 1:
            if abs(z) <= 10:
                if i + 1 < stop:
                    until = min(end, t[i+1]) if seg[i+1] == seg[i] else stamp
                else:
                    until = end if supported_end else stamp
                dwell += max(0, until - stamp)
            if reaction < 0 and abs(z) >= 40:
                reaction, when_reaction = int(z < 0), stamp
            if abs(z) >= 40:
                outer = 1 if z > 0 else -1
                changes += int(outer != last_outer)
                last_outer = outer
            if accepted < 0:
                if z < 20:
                    held_since = -1
                elif held_since < 0:
                    held_since = stamp
                elif stamp - held_since >= 30 * NS:
                    accepted, when_accept = 1, held_since + 30*NS
            elif retest == -1:
                if previous > 10 and z < -10:
                    retest = -2
                elif abs(z) <= 10:
                    retest, when_retest = 1, stamp
            elif retest == 1 and role < 0 and abs(z) >= 40:
                role = int(z > 0)
        previous = z
    if supported_end:
        if accepted < 0 and held_since >= 0 and held_since + 30*NS < end:
            accepted, when_accept = 1, held_since + 30*NS
        if touch == -1:
            touch = 0
        if touch == 1 and accepted == -1:
            accepted = 0
        if accepted == 1 and retest == -1:
            retest = 0
    return (touch, reaction, accepted, retest, role, when_touch, when_reaction,
            when_accept, when_retest, dwell, changes, int(supported_end))


@njit(cache=True)
def index_at(raw, t, seg, at):
    j = np.searchsorted(raw, at, "right")-1
    i = np.searchsorted(t, at, "right")-1
    if min(i, j) < 0 or at > raw[-1] or at - raw[j] > 15*NS or seg[i] < 0:
        return -1
    return i


@njit(cache=True)
def fill_trade(raw, t, bid, ask, seg, signal, side, take, stop, deadline, absolute_take=-1.):
    # BBO is in tenths of a dollar. Signals at the horizon cannot open a new position.
    entry = signal + LAT
    if entry >= deadline:
        return np.nan, -1, 0
    i = index_at(raw, t, seg, entry)
    k = index_at(raw, t, seg, signal)
    if i < 0 or k < 0 or seg[k] != seg[i]:
        return np.nan, -1, -1
    paid = ask[i] if side > 0 else bid[i]
    goal = take if absolute_take < 0 else (absolute_take - paid) * side
    trigger, reason = deadline, 3
    for j in range(i, np.searchsorted(t, deadline, "left")):
        if seg[j] != seg[i]:
            return np.nan, -1, -1
        quote = bid[j] if side > 0 else ask[j]
        pnl = side * (quote - paid)
        if pnl >= goal or pnl <= -stop:
            trigger, reason = max(entry,t[j]), 1 if pnl >= goal else 2
            break
    due = trigger + LAT
    j = index_at(raw,t,seg,due)
    if j < i or seg[j] != seg[i]:
        return np.nan, -1, -1
    liquid = bid[j] if side > 0 else ask[j]
    return side * (liquid - paid) / 10., due, reason
