"""Publication-clock fills for the POI trader, with explicit unresolved trades.

Both BID diagnostics and BBO scenarios enter on the first supported publication
strictly after decision + latency. A barrier only requests an exit; its fill
uses the same rule. Stop/take geometry is frozen from the observed entry price,
before explicit slippage and fees. Costs never move a barrier. This is a BBO
scenario, not a depth, queue, impact, margin or broker execution model.

``coverage_end_ns`` is an inclusive observation frontier. Support is strictly
younger than max_quote_age; a quote at exactly the expiry cannot bridge a gap.
No trade with unknown exit is removed or given zero profit. MFE and MAE describe
the observed liquidation path through the actual exit, before explicit costs.
"""

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
from numba import njit

from experiments.poi_interaction_v1.targets import quote_arrays


NS = 1_000_000_000
TICK_NANO = 100_000_000
STATUSES = ("EMPTY", "CENSORED", "COMPLETE")
REASONS = ("INVALID_DECISION", "ENTRY_TIMEOUT", "COVERAGE", "QUOTE_AGE_EXPIRED",
           "INVALID_QUOTE", "EPOCH_CHANGE", "STOP", "TAKE", "TIME", "EXIT_TIMEOUT")


@dataclass(frozen=True)
class ExecutionConfig:
    stop_ticks: float = 10
    take_ticks: float = 15
    max_hold_seconds: float = 120
    latency_ms: float = 100
    pending_timeout_seconds: float = 2
    max_quote_age_seconds: float = 30
    fee_roundtrip_per_oz: float = .30
    slippage_ticks_per_fill: float = 0
    quantity_oz: float = 100

    def __post_init__(self):
        values = np.asarray(list(self.__dict__.values()), dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Execution parameters must be finite and nonnegative")
        for name in ("stop_ticks", "take_ticks", "max_hold_seconds",
                     "max_quote_age_seconds", "quantity_oz"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.pending_timeout_seconds <= self.latency_ms / 1000:
            raise ValueError("Pending timeout must exceed latency")
        for name in ("stop_ticks", "take_ticks"):
            if round(getattr(self, name) * TICK_NANO) <= 0:
                raise ValueError("Barrier is smaller than price precision")
        if round(self.max_hold_seconds * NS) <= 0:
            raise ValueError("Holding period is smaller than clock precision")
        if round(self.max_quote_age_seconds * NS) <= 0:
            raise ValueError("Quote support is smaller than clock precision")
        if round(self.pending_timeout_seconds * NS) <= round(self.latency_ms * 1e6):
            raise ValueError("Rounded timeout must exceed rounded latency")


@njit(cache=True)
def _good(i, bid, ask, valid, epoch):
    return valid[i] and bid[i] > 0 and ask[i] > bid[i] and epoch[i] >= 0


@njit(cache=True)
def _quality(i, last, qt, bid, ask, valid, epoch, ordinal, token):
    if qt[i] < qt[last] or (qt[i] == qt[last] and ordinal[i] <= ordinal[last]):
        raise ValueError("Native publications must preserve time and equal-time ordinal order")
    if not _good(i, bid, ask, valid, epoch):
        return 4
    if epoch[i] != token:
        return 5
    return -1


@njit(cache=True)
def _liquidation(i, side, bbo, bid, ask):
    return ask[i] if bbo and side == -1 else bid[i]


@njit(cache=True)
def _kernel(qt, bid, ask, valid, epoch, ordinal, decision, decision_ns,
            coverage, side, bbo, latency, pending, age, hold, stop, take):
    # status, reason, entry, trigger index, trigger ns, trigger reason, exit,
    # settled ns, censor ns, censor publication index. A timer trigger refers
    # to the last known quote; clock-based censoring has no publication index.
    z = np.full(10, -1, dtype=np.int64)
    v = np.zeros(2, dtype=np.float64)  # signed minimum and maximum raw movement
    z[0], z[1] = 1, 2
    if not _good(decision, bid, ask, valid, epoch):
        z[0], z[1], z[7] = 0, 0, decision_ns
        return z, v
    if decision_ns - qt[decision] >= age:
        z[1], z[8] = 3, qt[decision] + age
        return z, v
    token = epoch[decision]
    last, i = decision, decision + 1
    ready, deadline = decision_ns + latency, decision_ns + pending
    while True:
        nxt = qt[i] if i < len(qt) else np.iinfo(np.int64).max
        frontier = min(nxt, deadline, coverage)
        if qt[last] + age <= frontier:
            z[1], z[8] = 3, qt[last] + age
            return z, v
        if coverage < min(nxt, deadline):
            z[1], z[8] = 2, coverage
            return z, v
        if nxt > deadline:
            z[0], z[1], z[7] = 0, 1, deadline
            return z, v
        reason = _quality(i, last, qt, bid, ask, valid, epoch, ordinal, token)
        if reason >= 0:
            z[1], z[8], z[9] = reason, qt[i], i
            return z, v
        last = i
        if qt[i] > ready:
            z[2] = i
            break
        i += 1

    entry = ask[i] if bbo and side == 1 else bid[i]
    due = qt[i] + hold
    while True:
        mark = side * (_liquidation(last, side, bbo, bid, ask) - entry)
        v[0], v[1] = min(v[0], mark), max(v[1], mark)
        if mark <= -stop or mark >= take:
            z[3], z[4], z[5] = last, qt[last], 6 if mark <= -stop else 7
            i = last + 1
            break
        i = last + 1
        nxt = qt[i] if i < len(qt) else np.iinfo(np.int64).max
        frontier = min(nxt, due, coverage)
        if qt[last] + age <= frontier:
            z[1], z[8] = 3, qt[last] + age
            return z, v
        if coverage < min(nxt, due):
            z[1], z[8] = 2, coverage
            return z, v
        # A supported timer requests exit before a same-time publication. That
        # publication remains in the subsequent pending-exit quality scan.
        if due <= nxt:
            z[3], z[4], z[5] = last, due, 8
            break
        reason = _quality(i, last, qt, bid, ask, valid, epoch, ordinal, token)
        if reason >= 0:
            z[1], z[8], z[9] = reason, qt[i], i
            return z, v
        last = i

    ready, deadline = z[4] + latency, z[4] + pending
    while True:
        nxt = qt[i] if i < len(qt) else np.iinfo(np.int64).max
        frontier = min(nxt, deadline, coverage)
        if qt[last] + age <= frontier:
            z[1], z[8] = 3, qt[last] + age
            return z, v
        if coverage < min(nxt, deadline):
            z[1], z[8] = 2, coverage
            return z, v
        if nxt > deadline:
            z[1], z[8] = 9, deadline
            return z, v
        reason = _quality(i, last, qt, bid, ask, valid, epoch, ordinal, token)
        if reason >= 0:
            z[1], z[8], z[9] = reason, qt[i], i
            return z, v
        last = i
        mark = side * (_liquidation(i, side, bbo, bid, ask) - entry)
        v[0], v[1] = min(v[0], mark), max(v[1], mark)
        if qt[i] > ready:
            z[0], z[1], z[6], z[7] = 2, z[5], i, qt[i]
            return z, v
        i += 1


def _integer(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def simulate_trade(q, decision_index, side, coverage_end_ns, config=None,
                   mode="bid", decision_ns=None):
    """One independent counterfactual; account sequencing belongs to the caller.

    ``decision_index`` is the exact last visible native publication, never the
    last row found by a timestamp search. For a timer decision, ``decision_ns``
    may be later than that publication. Later equal-time ordinals remain future.
    Pass a mapping of reused arrays to avoid per-trade DataFrame materialization.
    No whole-day scan or copy is performed. The loader owns whole-tape ordering;
    the kernel verifies every publication actually encountered by this trade.
    """
    c = ExecutionConfig() if config is None else (
        ExecutionConfig(**config) if isinstance(config, Mapping) else config)
    if not isinstance(c, ExecutionConfig):
        raise TypeError("config must be ExecutionConfig or a field mapping")
    if mode not in ("bid", "bbo"):
        raise ValueError("mode must be bid or bbo")
    a = quote_arrays(q)
    if "ask_nano" not in a:
        raise ValueError("ask_nano is required to validate native BBO quality")
    d = _integer("decision_index", decision_index)
    s = _integer("side", side)
    coverage = _integer("coverage_end_ns", coverage_end_ns)
    if not 0 <= d < len(a["available_ns"]) or s not in (-1, 1):
        raise ValueError("In-range decision_index and side in {-1,+1} required")
    qt = a["available_ns"]
    when = int(qt[d]) if decision_ns is None else _integer("decision_ns", decision_ns)
    if when < int(qt[d]) or when > coverage or when < 0:
        raise ValueError("Decision must be within observed coverage and after its quote")
    if d + 1 < len(qt) and int(qt[d + 1]) < when:
        raise ValueError("decision_index omits an already available publication")
    if when + round((c.pending_timeout_seconds * 2 + c.max_hold_seconds) * NS) > np.iinfo(np.int64).max:
        raise ValueError("Execution clock overflows int64")
    z, v = _kernel(qt, a["bid_nano"], a["ask_nano"], a["valid"],
                   a["epoch"], a["source_ordinal"], d, when, coverage, s, mode == "bbo",
                   round(c.latency_ms * 1e6), round(c.pending_timeout_seconds * NS),
                   round(c.max_quote_age_seconds * NS), round(c.max_hold_seconds * NS),
                   round(c.stop_ticks * TICK_NANO), round(c.take_ticks * TICK_NANO))
    row = dict(status=STATUSES[z[0]], reason=REASONS[z[1]], mode=mode, side=s,
               decision_index=d, decision_ns=when,
               decision_source_ordinal=int(a["source_ordinal"][d]),
               settled_ns=int(z[7]) if z[7] >= 0 else None,
               censor_ns=int(z[8]) if z[8] >= 0 else None,
               censor_index=int(z[9]) if z[9] >= 0 else None,
               censor_source_ordinal=int(a["source_ordinal"][z[9]]) if z[9] >= 0 else None,
               trigger_reason=REASONS[z[5]] if z[5] >= 0 else None,
               quantity_oz=float(c.quantity_oz),
               holding_seconds=None, gross_per_oz=None, net_per_oz=None,
               gross_pnl=None, net_pnl=None, mfe_per_oz=None, mae_per_oz=None,
               fee_per_oz=float(c.fee_roundtrip_per_oz if mode == "bbo" else 0),
               slippage_per_oz=float(2 * c.slippage_ticks_per_fill * .1 if mode == "bbo" else 0),
               stop_price=None, take_price=None,
               entry_spread_per_oz=None, exit_spread_per_oz=None)
    slip = c.slippage_ticks_per_fill * .1 if mode == "bbo" else 0.
    for name, pos in (("entry", 2), ("trigger", 3), ("exit", 6)):
        idx = int(z[pos])
        row.update({name + "_index": None, name + "_ns": None,
                    name + "_source_ordinal": None, name + "_price": None,
                    name + "_observation_price": None})
        if idx < 0:
            continue
        use_ask = mode == "bbo" and ((name == "entry" and s == 1) or (name != "entry" and s == -1))
        price = int(a["ask_nano" if use_ask else "bid_nano"][idx]) / NS
        fill_price = price + (s * slip if name == "entry" else -s * slip)
        row.update({name + "_index": idx,
                    name + "_ns": int(z[4]) if name == "trigger" else int(qt[idx]),
                    name + "_source_ordinal": int(a["source_ordinal"][idx]),
                    name + "_observation_price": price,
                    name + "_price": price if name == "trigger" else fill_price})
    if z[2] >= 0:
        e = int(z[2])
        row["stop_price"] = row["entry_observation_price"] - s * c.stop_ticks * .1
        row["take_price"] = row["entry_observation_price"] + s * c.take_ticks * .1
        row["entry_spread_per_oz"] = int(a["ask_nano"][e] - a["bid_nano"][e]) / NS
        row["mae_per_oz"], row["mfe_per_oz"] = float(v[0] / NS), float(v[1] / NS)
    if z[6] >= 0:
        e, x = int(z[2]), int(z[6])
        # Difference integer observation prices before conversion; avoid loss of
        # a tick when two prices near $4,000 are subtracted as floats.
        entry_obs = int(a["ask_nano" if mode == "bbo" and s == 1 else "bid_nano"][e])
        exit_obs = int(a["ask_nano" if mode == "bbo" and s == -1 else "bid_nano"][x])
        gross = s * (exit_obs - entry_obs) / NS - 2 * slip
        net = gross - row["fee_per_oz"]
        row.update(holding_seconds=(int(qt[x]) - int(qt[e])) / NS,
                   gross_per_oz=float(gross), net_per_oz=float(net),
                   gross_pnl=float(gross * c.quantity_oz), net_pnl=float(net * c.quantity_oz),
                   exit_spread_per_oz=int(a["ask_nano"][x] - a["bid_nano"][x]) / NS)
    return row
