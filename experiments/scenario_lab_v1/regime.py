"""Causal adaptive zigzag and mechanical regime card on the decision clock.

Threshold h is adaptive: h = max(h_min, m * sigma_300), where sigma_300 is the
EW realized volatility of one-second mid changes scaled to 300 seconds. h is
frozen at each confirmed pivot, so a leg has one well-defined threshold.
A pivot becomes known only when the opposite move of h is observed (time of
knowing = confirmation second), never at the extreme itself.

Regime from the last four confirmed pivots (H1,L1 older, H2,L2 newer):
  RANGE  |H2-H1|<=tol and |L2-L1|<=tol,  tol = 0.25 * mean leg
  UP     H2>H1+tol and L2>L1+tol
  DOWN   H2<H1-tol and L2<L1-tol
  MIXED  otherwise; NONE before four pivots.
COMPRESS flag: the three legs shrink, last < 0.7 * first.
"""
from __future__ import annotations
import numpy as np
from numba import njit

NONE, RANGE, UP, DOWN, MIXED = 0, 1, 2, 3, 4
NAMES = {NONE: 'NONE', RANGE: 'RANGE', UP: 'UP', DOWN: 'DOWN', MIXED: 'MIXED'}
FIELDS = ('ready', 'dir', 'ext', 'h', 'sigma300', 'pivots', 'p0', 'p1', 'p2', 'p3', 't3',
          'regime', 'compress', 'top', 'bot', 'amp', 'abar', 'last_leg', 'open_leg')


@njit(cache=True)
def _card(mid, ok, m, h_min, half_life, warm, reset_gap):
    n = len(mid)
    ready = np.zeros(n, np.bool_)
    dir_ = np.zeros(n, np.int64)
    ext_ = np.full(n, np.nan)
    h_ = np.full(n, np.nan)
    sig_ = np.full(n, np.nan)
    pcount = np.zeros(n, np.int64)
    P = np.full((n, 4), np.nan)
    t3 = np.zeros(n, np.int64)
    reg = np.zeros(n, np.int64)
    comp = np.zeros(n, np.bool_)
    top = np.full(n, np.nan); bot = np.full(n, np.nan); amp = np.full(n, np.nan)
    abar = np.full(n, np.nan); lastleg = np.full(n, np.nan); openleg = np.full(n, np.nan)

    a = 1.0 - 0.5 ** (1.0 / half_life)
    var = 0.0; nvar = 0; last = np.nan; gap = 0
    d = 0; ext = np.nan; hi = np.nan; lo = np.nan; h = np.nan; pc = 0
    piv = np.full(4, np.nan); ptype = np.zeros(4, np.int64)
    for i in range(n):
        if not ok[i]:
            gap += 1
            if gap >= reset_gap:
                d = 0; ext = np.nan; hi = np.nan; lo = np.nan; pc = 0; last = np.nan
                piv[:] = np.nan; ptype[:] = 0; nvar = 0; var = 0.0
            continue
        gap = 0
        p = mid[i]
        if last == last:
            dd = p - last
            var = (1 - a) * var + a * dd * dd
            nvar += 1
        last = p
        if nvar < warm:
            continue
        sig = np.sqrt(var * 300.0)
        hcur = max(h_min, m * sig)
        pushed = 0; ptp = 0; pval = 0.0
        if d == 0:
            if hi != hi:
                hi = p; lo = p; h = hcur
            if p > hi: hi = p
            if p < lo: lo = p
            if p - lo >= h:
                pushed = 1; pval = lo; ptp = -1; d = 1; ext = p
            elif hi - p >= h:
                pushed = 1; pval = hi; ptp = 1; d = -1; ext = p
        elif d == 1:
            if p > ext:
                ext = p
            elif ext - p >= h:
                pushed = 1; pval = ext; ptp = 1; d = -1; ext = p
        else:
            if p < ext:
                ext = p
            elif p - ext >= h:
                pushed = 1; pval = ext; ptp = -1; d = 1; ext = p
        if pushed:
            for k in range(3):
                piv[k] = piv[k + 1]; ptype[k] = ptype[k + 1]
            piv[3] = pval; ptype[3] = ptp; pc += 1; h = hcur
        ready[i] = d != 0
        dir_[i] = d; ext_[i] = ext; h_[i] = h; sig_[i] = sig; pcount[i] = pc
        for k in range(4):
            P[i, k] = piv[k]
        t3[i] = ptype[3]
        if pc >= 1:
            openleg[i] = abs(ext - piv[3])
        if pc >= 2:
            lastleg[i] = abs(piv[3] - piv[2])
        if pc >= 4:
            if ptype[3] == 1:
                H2 = piv[3]; L2 = piv[2]; H1 = piv[1]; L1 = piv[0]
            else:
                L2 = piv[3]; H2 = piv[2]; L1 = piv[1]; H1 = piv[0]
            a1 = abs(piv[1] - piv[0]); a2 = abs(piv[2] - piv[1]); a3 = abs(piv[3] - piv[2])
            ab = (a1 + a2 + a3) / 3.0
            tol = 0.25 * ab
            r = MIXED
            if abs(H2 - H1) <= tol and abs(L2 - L1) <= tol:
                r = RANGE
            elif H2 > H1 + tol and L2 > L1 + tol:
                r = UP
            elif H2 < H1 - tol and L2 < L1 - tol:
                r = DOWN
            reg[i] = r
            comp[i] = (a3 < a2) and (a2 < a1) and (a3 < 0.7 * a1)
            top[i] = max(H1, H2); bot[i] = min(L1, L2); amp[i] = top[i] - bot[i]; abar[i] = ab
    return ready, dir_, ext_, h_, sig_, pcount, P, t3, reg, comp, top, bot, amp, abar, lastleg, openleg


def regime_card(mid, ok, *, m, h_min, half_life=300.0, warm=120, reset_gap=30):
    mid = np.asarray(mid, float); ok = np.asarray(ok, bool) & np.isfinite(mid)
    out = _card(mid, ok, float(m), float(h_min), float(half_life), int(warm), int(reset_gap))
    ready, d, ext, h, sig, pc, P, t3, reg, comp, top, bot, amp, abar, lastleg, openleg = out
    return dict(ready=ready, dir=d, ext=ext, h=h, sigma300=sig, pivots=pc,
                p0=P[:, 0], p1=P[:, 1], p2=P[:, 2], p3=P[:, 3], t3=t3, regime=reg, compress=comp,
                top=top, bot=bot, amp=amp, abar=abar, last_leg=lastleg, open_leg=openleg)
