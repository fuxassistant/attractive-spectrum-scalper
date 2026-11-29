"""Sleeping-expert manager over the shadow portfolio.

Every scenario trades on paper on every own setup (shadow). The manager owns one
real position. At a scenario's entry time t it may follow that shadow trade only if
  * the account is flat at t,
  * the scenario is ACTIVE: lower bound of its EW mean net per trade > 0,
    computed from shadow trades whose feedback availability is <= t,
  * and n_eff of that memory >= n_min.
A downward CUSUM on standardized matured results is a fast kill: when it fires,
the scenario's memory is erased (quarantine) and it must earn activity again
from fresh shadow trades. WAIT is the default; it is never penalized or forced.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class ManagerConfig:
    half_life_trades: float = 40.0
    z: float = 1.0
    n_min: float = 15.0
    cusum_k: float = 0.5
    cusum_h: float = 5.0
    kill: bool = True
    gate: bool = True       # False -> 'gambler': follows any shadow entry when flat


class _Memory:
    def __init__(self, half_life):
        self.w = 0.5 ** (1.0 / half_life)
        self.reset()

    def reset(self):
        self.s0 = self.s1 = self.s2 = self.q = 0.0
        self.cusum = 0.0
        self.n = 0

    def add(self, x):
        w = self.w
        self.s0 = w * self.s0 + 1; self.s1 = w * self.s1 + x; self.s2 = w * self.s2 + x * x
        self.q = w * w * self.q + 1; self.n += 1

    @property
    def neff(self):
        return self.s0 * self.s0 / self.q if self.q else 0.0

    def stats(self):
        if self.s0 == 0:
            return np.nan, np.nan
        m = self.s1 / self.s0
        v = max(self.s2 / self.s0 - m * m, 1e-12)
        return m, np.sqrt(v)

    def lcb(self, z):
        m, s = self.stats()
        if m != m:
            return -np.inf
        return m - z * s / np.sqrt(max(self.neff, 1e-9))


def run_manager(trades: pd.DataFrame, cfg: ManagerConfig):
    """Optional exact execution/feedback clocks override legacy decision exit_ns.

    Censored marks with outcome_observed=False never enter learning. Their
    occupancy still uses exit_available_ns; callers must report incomplete
    accounts if such a row is actually selected.
    """
    t = trades.sort_values(['entry_ns', 'scenario']).reset_index(drop=True)
    names = sorted(t.scenario.unique())
    mem = {k: _Memory(cfg.half_life_trades) for k in names}
    available = t.get('feedback_available_ns', t.get('exit_available_ns', t.exit_ns))
    observed = t.get('outcome_observed', pd.Series(True, index=t.index))
    matured = t.loc[observed, ['scenario','net']].copy()
    matured['available_ns'] = available.loc[observed].astype(np.int64)
    by_exit = matured.sort_values('available_ns', kind='stable')[['available_ns', 'scenario', 'net']].to_numpy(object)
    ptr = 0
    busy_until = -1
    taken = np.zeros(len(t), bool); lcb_at = np.full(len(t), np.nan); neff_at = np.zeros(len(t))
    kills = []
    entry = t.entry_ns.to_numpy(np.int64)
    exit_ = t.get('exit_available_ns',t.exit_ns).to_numpy(np.int64)
    scen = t.scenario.to_numpy(object)
    i = 0
    while i < len(t):
        now = entry[i]
        while ptr < len(by_exit) and by_exit[ptr][0] <= now:
            _, k, x = by_exit[ptr]; ptr += 1
            m = mem[k]
            mu, sd = m.stats()
            if cfg.kill and m.n >= 5 and sd == sd:
                m.cusum = max(0.0, m.cusum + (-(x - 0.0) / sd) - cfg.cusum_k)
            m.add(float(x))
            if cfg.kill and m.cusum > cfg.cusum_h:
                kills.append(dict(ns=int(now), scenario=k, n=m.n))
                m.reset()
        j = i
        while j < len(t) and entry[j] == now:
            j += 1
        best = -1; best_lcb = -np.inf
        for r in range(i, j):
            m = mem[scen[r]]; lc = m.lcb(cfg.z); lcb_at[r] = lc; neff_at[r] = m.neff
            if now < busy_until:
                continue
            if cfg.gate and not (lc > 0 and m.neff >= cfg.n_min):
                continue
            score = lc if cfg.gate else -r
            if score > best_lcb:
                best_lcb = score; best = r
        if best >= 0:
            taken[best] = True; busy_until = exit_[best]
        i = j
    t['taken'] = taken; t['lcb_at_entry'] = lcb_at; t['neff_at_entry'] = neff_at
    return t, pd.DataFrame(kills)


def summarize_account(t):
    real = t[t.taken]
    days = t.date.unique()
    daily = real.groupby('date').net.sum().reindex(days, fill_value=0.0)
    return dict(trades=int(len(real)), net=float(real.net.sum()), mean_per_trade=float(real.net.mean()) if len(real) else None,
                gross_mid=float(real.gross_mid.sum()), active_days=int((real.groupby('date').size() > 0).sum()),
                days=int(len(days)), positive_days=int((daily > 0).sum()), negative_days=int((daily < 0).sum()),
                worst_day=float(daily.min()), best_day=float(daily.max()),
                by_scenario=real.groupby('scenario').net.agg(['size', 'sum']).round(3).reset_index().to_dict('records'))
