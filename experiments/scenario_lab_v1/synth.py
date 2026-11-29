"""Synthetic worlds on the same SecondTape contract (positive and null controls).

NULL      driftless random walk with stochastic volatility, tick grid, random spread.
REGIME    alternating segments: RANGE (mean reversion with soft walls of half width w)
          and TREND (drift). Range bounce / pullback / breakout have real structure here.
Fills use the NEXT second's quote (1 s latency), more conservative than native 100 ms.
Parameters are rough GC-like magnitudes (sigma ~0.15 USD/sqrt(s), spread 2-4 ticks).
"""
from __future__ import annotations
import numpy as np
from .tape import SecondTape, _hm

TICK = 0.1


def _segments(rng, n, mean_seconds, kinds, probs):
    out = []; i = 0
    while i < n:
        L = int(max(600, rng.exponential(mean_seconds)))
        out.append((i, min(n, i + L), rng.choice(kinds, p=probs)))
        i += L
    return out


def synthetic_day(world, seed, config, date='synthetic', strength=1.0, day_index=0):
    rng = np.random.default_rng(seed)
    flat_by = _hm(config['flat_by_utc']); n = flat_by + 2
    # Stochastic volatility: log sigma AR(1) on a 10-minute scale.
    base = 0.15
    logs = np.empty(n); x = 0.0; phi = np.exp(-1 / 600)
    e = rng.standard_normal(n)
    for i in range(n):
        x = phi * x + np.sqrt(1 - phi * phi) * 0.35 * e[i]; logs[i] = x
    sigma = base * np.exp(logs - 0.35 ** 2 / 2)
    eps = rng.standard_normal(n)
    P = np.empty(n); P[0] = 4000.0
    if world == 'null':
        for i in range(1, n):
            P[i] = P[i - 1] + sigma[i] * eps[i]
        kinds = np.zeros(n, np.int8)
    elif world == 'regime':
        segs = _segments(rng, n, 2400, np.array([1, 2]), np.array([.5, .5]))
        kinds = np.zeros(n, np.int8)
        for a, b, kind in segs:
            kinds[a:b] = kind
            if a == 0:
                start = P[0]
            else:
                start = P[a - 1]
            c = start; w = rng.uniform(2.5, 5.0); sd = 0.6 * w
            mu = rng.choice([-1, 1]) * rng.uniform(4, 8) / 1800 * strength
            for i in range(max(a, 1), b):
                prev = P[i - 1]
                if kind == 1:
                    theta = strength * sigma[i] ** 2 / (2 * sd * sd)
                    step = theta * (c - prev) + sigma[i] * eps[i]
                    dev = prev + step - c
                    if abs(dev) > w:
                        step -= strength * 0.3 * np.sign(dev) * (abs(dev) - w)
                    P[i] = prev + step
                else:
                    P[i] = prev + mu + sigma[i] * eps[i]
    else:
        raise ValueError(world)
    spread = rng.choice([2, 3, 4], size=n, p=[.25, .5, .25]) * TICK
    bid = np.round((P - spread / 2) / TICK) * TICK
    ask = np.round(bid / TICK + spread / TICK) * TICK
    bid = bid.round(2); ask = ask.round(2)
    tape = SecondTape(date=date, t0_ns=int(day_index) * 86400 * 10**9, mid=((bid + ask) / 2)[:-1], bid=bid[:-1], ask=ask[:-1],
                      ok=np.ones(n - 1, bool), bid_fill=bid[1:], ask_fill=ask[1:], fill_ok=np.ones(n - 1, bool),
                      trade_start=_hm(config['trade_start_utc']), trade_end=_hm(config['trade_end_utc']),
                      flat_by=flat_by, source=f'synthetic:{world}:{seed}')
    return tape, kinds[:-1]
