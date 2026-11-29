"""Readable local scenarios as small automata; each runs its own shadow position.

A scenario = precondition on the regime card + entry trigger + exit plan +
management (breakeven, trailing) + invalidation (stop beyond the structure that
justified the trade). All distances are in units of the structure that created
the setup (range amplitude A, last leg, mean leg or h), never fixed dollars.

Entry: decided at second i from data <= i; filled at the latency fill quote of i
(buy ask / sell bid). Exits are checked from i+1 on the decision bid/ask and
filled at that second's latency quote. One open position per scenario instance;
re-entry requires a new confirmed pivot (fresh structure), so a setup is not
traded repeatedly while it persists.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from numba import njit
from .regime import RANGE, UP, DOWN

RANGE_BOUNCE, TREND_PULLBACK, BREAKOUT, COUNTER_EXTENSION, TREND_CONTINUATION = 0, 1, 2, 3, 4
FAMILY = {RANGE_BOUNCE: 'range_bounce', TREND_PULLBACK: 'trend_pullback', BREAKOUT: 'breakout',
          COUNTER_EXTENSION: 'counter_extension', TREND_CONTINUATION: 'trend_continuation'}
EXIT_REASONS = ('STOP', 'BREAKEVEN', 'TRAIL', 'TAKE', 'TIME', 'FLAT', 'GAP')


@dataclass(frozen=True)
class Scenario:
    name: str
    family: int
    zone: float          # p0: entry zone / extension threshold
    stall: float         # p1: required bounce from extreme before entry (stall)
    stop_buffer: float   # p2
    target: float        # p3: nan -> no fixed take
    breakeven: float     # p4: favourable move (structure units) that arms breakeven
    trail: float         # p5: trailing distance in h after breakeven; nan -> none
    max_hold: float      # p6 seconds
    min_structure: float  # p7: minimal structure size in USD/oz (cost guard)
    text: str = field(default='', compare=False)

    def params(self):
        return np.array([self.zone, self.stall, self.stop_buffer, self.target, self.breakeven,
                         self.trail, self.max_hold, self.min_structure], float)


@njit(cache=True)
def _setup(fam, p, i, side_req, mid, d, ext, h, pc, p2, p3, t3, reg, comp, top, bot, amp, abar, lastleg, openleg):
    """Returns side, stop, target, be_distance, trail_distance, structure. side 0 = no setup."""
    price = mid[i]
    if fam == 0:  # RANGE_BOUNCE
        A = amp[i]
        if reg[i] != RANGE or not (A >= p[7]):
            return 0, 0., 0., 0., 0., 0.
        if d[i] == -1 and side_req >= 0:
            e = ext[i]
            if e <= bot[i] + p[0] * A and e >= bot[i] - p[2] * A and price - e >= p[1] * A and price <= bot[i] + 0.4 * A:
                return 1, e - p[2] * A, top[i] - p[3] * A, p[4] * A, np.nan, A
        if d[i] == 1 and side_req <= 0:
            e = ext[i]
            if e >= top[i] - p[0] * A and e <= top[i] + p[2] * A and e - price >= p[1] * A and price >= top[i] - 0.4 * A:
                return -1, e + p[2] * A, bot[i] + p[3] * A, p[4] * A, np.nan, A
        return 0, 0., 0., 0., 0., 0.
    if fam == 1:  # TREND_PULLBACK
        L = lastleg[i]
        if not (L >= p[7]):
            return 0, 0., 0., 0., 0., 0.
        if reg[i] == UP and t3[i] == 1 and d[i] == -1 and side_req >= 0:
            pull = p3[i] - ext[i]
            if pull >= p[0] * L and pull <= 0.8 * L and price - ext[i] >= p[1] * L:
                tgt = p3[i] + p[3] * L if p[3] == p[3] else np.nan
                return 1, ext[i] - p[2] * L, tgt, p[4] * L, p[5] * h[i], L
        if reg[i] == DOWN and t3[i] == -1 and d[i] == 1 and side_req <= 0:
            pull = ext[i] - p3[i]
            if pull >= p[0] * L and pull <= 0.8 * L and ext[i] - price >= p[1] * L:
                tgt = p3[i] - p[3] * L if p[3] == p[3] else np.nan
                return -1, ext[i] + p[2] * L, tgt, p[4] * L, p[5] * h[i], L
        return 0, 0., 0., 0., 0., 0.
    if fam == 2:  # BREAKOUT of a range or compression
        A = amp[i]
        if not ((reg[i] == RANGE or comp[i]) and A >= p[7]):
            return 0, 0., 0., 0., 0., 0.
        if d[i] == 1 and side_req >= 0 and price > top[i] + p[0] * A and price <= top[i] + 0.35 * A:
            tgt = top[i] + p[3] * A if p[3] == p[3] else np.nan
            return 1, top[i] - p[2] * A, tgt, p[4] * A, p[5] * h[i], A
        if d[i] == -1 and side_req <= 0 and price < bot[i] - p[0] * A and price >= bot[i] - 0.35 * A:
            tgt = bot[i] - p[3] * A if p[3] == p[3] else np.nan
            return -1, bot[i] + p[2] * A, tgt, p[4] * A, p[5] * h[i], A
        return 0, 0., 0., 0., 0., 0.
    if fam == 3:  # COUNTER_EXTENSION: fade an overextended open leg after a stall
        x = openleg[i]
        if pc[i] < 4 or not (x >= p[0] * abar[i]) or not (x >= p[7]):
            return 0, 0., 0., 0., 0., 0.
        if d[i] == 1 and side_req <= 0 and ext[i] - price >= p[1] * x:
            return -1, ext[i] + p[2] * x, ext[i] - p[3] * x, p[4] * x, np.nan, x
        if d[i] == -1 and side_req >= 0 and price - ext[i] >= p[1] * x:
            return 1, ext[i] - p[2] * x, ext[i] + p[3] * x, p[4] * x, np.nan, x
        return 0, 0., 0., 0., 0., 0.
    if fam == 4:  # TREND_CONTINUATION: new extreme beyond the last pivot in trend direction
        B = abar[i]
        if not (B >= p[7]):
            return 0, 0., 0., 0., 0., 0.
        if reg[i] == UP and t3[i] == -1 and d[i] == 1 and side_req >= 0:
            H2 = p2[i]
            if price > H2 + p[0] * B and price <= H2 + 0.4 * B:
                tgt = H2 + p[3] * B if p[3] == p[3] else np.nan
                return 1, H2 - p[2] * B, tgt, p[4] * B, p[5] * h[i], B
        if reg[i] == DOWN and t3[i] == 1 and d[i] == -1 and side_req <= 0:
            L2 = p2[i]
            if price < L2 - p[0] * B and price >= L2 - 0.4 * B:
                tgt = L2 - p[3] * B if p[3] == p[3] else np.nan
                return -1, L2 + p[2] * B, tgt, p[4] * B, p[5] * h[i], B
        return 0, 0., 0., 0., 0., 0.
    return 0, 0., 0., 0., 0., 0.


@njit(cache=True)
def _simulate(fam, p, side_req, fee, mid, bid, ask, ok, bidf, askf, fok, t_start, t_end, flat_by,
              ready, d, ext, h, pc, p2, p3, t3, reg, comp, top, bot, amp, abar, lastleg, openleg):
    n = len(mid)
    cap = 4096
    out = np.full((cap, 16), np.nan)
    k = 0
    pos = 0; entry_px = 0.; entry_mid = 0.; stop = 0.; tgt = np.nan; be = 0.; trail = np.nan
    armed = False; best = 0.; worst = 0.; ent_i = -1; struct = 0.; last_pc = -1; stop0 = 0.
    gap = 0; reg0 = 0; pending_exit = -1
    for i in range(n):
        if pos != 0:
            if i >= flat_by and pending_exit < 0:
                pending_exit = 5
            if not ok[i]:
                gap += 1
                if gap >= 30 and pending_exit < 0:
                    pending_exit = 6
                continue
            gap = 0
            m = mid[i]
            fav = pos * (m - entry_mid)
            if fav > best: best = fav
            if fav < worst: worst = fav
            if pending_exit < 0:
                if not armed and fav >= be:
                    armed = True
                    if pos == 1:
                        stop = max(stop, entry_px + fee)
                    else:
                        stop = min(stop, entry_px - fee)
                if armed and trail == trail:
                    if pos == 1:
                        stop = max(stop, entry_mid + best - trail)
                    else:
                        stop = min(stop, entry_mid - best + trail)
                if pos == 1:
                    if bid[i] <= stop:
                        pending_exit = 0 if not armed else (1 if trail != trail else 2)
                    elif tgt == tgt and bid[i] >= tgt:
                        pending_exit = 3
                else:
                    if ask[i] >= stop:
                        pending_exit = 0 if not armed else (1 if trail != trail else 2)
                    elif tgt == tgt and ask[i] <= tgt:
                        pending_exit = 3
                if pending_exit < 0 and i - ent_i >= p[6]:
                    pending_exit = 4
            if pending_exit >= 0 and fok[i]:
                px = bidf[i] if pos == 1 else askf[i]
                net = pos * (px - entry_px) - fee
                if k < cap:
                    out[k, 0] = ent_i; out[k, 1] = i; out[k, 2] = pos; out[k, 3] = entry_px; out[k, 4] = px
                    out[k, 5] = net; out[k, 6] = pos * (m - entry_mid); out[k, 7] = struct
                    out[k, 8] = abs(entry_mid - stop0); out[k, 9] = best; out[k, 10] = worst
                    out[k, 11] = pending_exit; out[k, 12] = reg0; out[k, 13] = entry_mid
                    out[k, 14] = askf[ent_i] - bidf[ent_i]; out[k, 15] = h[ent_i]
                    k += 1
                pos = 0; pending_exit = -1
            continue
        if i < t_start or i > t_end or not ok[i] or not fok[i] or not ready[i]:
            continue
        if pc[i] == last_pc:
            continue
        s, st, tg, bd, tr, sz = _setup(fam, p, i, side_req, mid, d, ext, h, pc, p2, p3, t3, reg, comp, top, bot, amp, abar, lastleg, openleg)
        if s == 0:
            continue
        pos = s; ent_i = i; last_pc = pc[i]
        entry_px = askf[i] if s == 1 else bidf[i]
        entry_mid = mid[i]; stop = st; stop0 = st; tgt = tg; be = bd; trail = tr; struct = sz
        armed = False; best = 0.; worst = 0.; gap = 0; reg0 = reg[i]; pending_exit = -1
    if pos != 0 and k < cap:
        # Unfilled at the end of the tape: marked at the last supported decision quote, reason GAP.
        j = n - 1
        while j > ent_i and not ok[j]:
            j -= 1
        px = bid[j] if pos == 1 else ask[j]
        if px != px:
            px = entry_px
        out[k, 0] = ent_i; out[k, 1] = j; out[k, 2] = pos; out[k, 3] = entry_px; out[k, 4] = px
        out[k, 5] = pos * (px - entry_px) - fee; out[k, 6] = pos * (mid[j] - entry_mid); out[k, 7] = struct
        out[k, 8] = abs(entry_mid - stop0); out[k, 9] = best; out[k, 10] = worst; out[k, 11] = 6
        out[k, 12] = reg0; out[k, 13] = entry_mid; out[k, 14] = askf[ent_i] - bidf[ent_i]; out[k, 15] = h[ent_i]
        k += 1
    return out[:k]


COLUMNS = ('entry_s', 'exit_s', 'side', 'entry_px', 'exit_px', 'net', 'gross_mid', 'structure',
           'risk', 'mfe', 'mae', 'reason', 'regime', 'entry_mid', 'entry_spread', 'h')


def simulate(scenario, tape, card, fee, side=0, price_basis='mid'):
    if price_basis not in ('mid', 'bbo'):
        raise ValueError('Unknown execution price basis: '+price_basis)
    if price_basis == 'mid' and fee != 0:
        raise ValueError('MID research charges zero costs; keep fees in reference_costs')
    c = card
    p2 = np.ascontiguousarray(c['p2']); p3 = np.ascontiguousarray(c['p3'])
    bid, ask = (tape.mid, tape.mid) if price_basis == 'mid' else (tape.bid, tape.ask)
    fill_mid = (tape.bid_fill + tape.ask_fill) / 2
    bidf, askf = (fill_mid, fill_mid) if price_basis == 'mid' else (tape.bid_fill, tape.ask_fill)
    out = _simulate(scenario.family, scenario.params(), int(side), float(fee), tape.mid, bid, ask,
                    tape.ok, bidf, askf, tape.fill_ok, tape.trade_start, tape.trade_end,
                    tape.flat_by, c['ready'], c['dir'], c['ext'], c['h'], c['pivots'], p2, p3, c['t3'],
                    c['regime'], c['compress'], c['top'], c['bot'], c['amp'], c['abar'], c['last_leg'], c['open_leg'])
    f = pd.DataFrame(out, columns=COLUMNS)
    for col in ('entry_s', 'exit_s', 'side', 'reason', 'regime'):
        f[col] = f[col].astype(np.int64)
    f['reason'] = [EXIT_REASONS[r] for r in f.reason]
    f.insert(0, 'scenario', scenario.name)
    f.insert(1, 'date', tape.date)
    f['entry_ns'] = tape.t0_ns + (f.entry_s + 1) * 1_000_000_000
    f['exit_ns'] = tape.t0_ns + (f.exit_s + 1) * 1_000_000_000
    f['price_basis'] = price_basis
    f['fee_charged_per_oz'] = float(fee)
    f['observed_native_entry_spread'] = (tape.ask_fill-tape.bid_fill)[f.entry_s.to_numpy()]
    return f


def library(scales):
    """Fixed before any real-data run. Two variants per family per scale, mirrored sides inside."""
    out = []
    nan = float('nan')
    for sc in scales:
        tag = sc['name']; a_min = sc['min_structure']
        out += [
            Scenario(f'{tag}:range_bounce:to_far', RANGE_BOUNCE, .20, .10, .15, .15, .40, nan, 1800, a_min,
                     'В боковике у границы после остановки — к противоположной границе; безубыток после 0.4A'),
            Scenario(f'{tag}:range_bounce:to_mid', RANGE_BOUNCE, .20, .10, .15, .50, .25, nan, 1200, a_min,
                     'В боковике у границы после остановки — до середины; безубыток после 0.25A'),
            Scenario(f'{tag}:trend_pullback:trail', TREND_PULLBACK, .35, .12, .10, nan, .40, 1.0, 2400, a_min,
                     'В тренде на откате 35–80% ноги после остановки — по тренду, трейлинг h после безубытка'),
            Scenario(f'{tag}:trend_pullback:take', TREND_PULLBACK, .35, .12, .10, .50, .30, nan, 1800, a_min,
                     'В тренде на откате — по тренду до нового экстремума +0.5 ноги'),
            Scenario(f'{tag}:breakout:measured', BREAKOUT, .10, 0., .25, 1.0, .50, 1.0, 1800, a_min,
                     'Пробой боковика/сжатия на 0.1A — цель 1A за границей, трейлинг после безубытка'),
            Scenario(f'{tag}:breakout:trail', BREAKOUT, .10, 0., .25, nan, .35, .75, 2400, a_min,
                     'Пробой боковика/сжатия — без тейка, трейлинг 0.75h'),
            Scenario(f'{tag}:counter_ext:half', COUNTER_EXTENSION, 2.5, .20, .10, .50, .15, nan, 1200, a_min,
                     'Нога > 2.5 средних и откат 20% от экстремума — против ноги до половины'),
            Scenario(f'{tag}:counter_ext:third', COUNTER_EXTENSION, 2.0, .15, .10, .33, .10, nan, 900, a_min,
                     'Нога > 2 средних и откат 15% — против ноги до трети'),
            Scenario(f'{tag}:continuation:trail', TREND_CONTINUATION, .10, 0., .30, nan, .40, 1.0, 2400, a_min,
                     'В тренде новый экстремум за прошлой вершиной — по тренду, трейлинг h'),
        ]
    return out
