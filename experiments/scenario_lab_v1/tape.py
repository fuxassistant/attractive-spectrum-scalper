"""One-second decision clock over native BBO publications.

Decision at second s uses only the last publication with available_ns <= end of s.
Fills use the last publication <= end of s + latency (taker: buy ask, sell bid).
Regime and scenario logic read the midpoint on this clock, which removes most of
the native BID flicker without inventing prices. Nothing here reads the future
except the separately named fill arrays, which belong to execution only.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / 'data/derived/full_mbo_v1'
NS = 1_000_000_000


@dataclass
class SecondTape:
    date: str
    t0_ns: int            # start of second 0 (UTC midnight of date)
    mid: np.ndarray       # decision clock midpoint, USD/oz (nan when not ok)
    bid: np.ndarray       # decision clock bid
    ask: np.ndarray       # decision clock ask
    ok: np.ndarray        # supported decision second
    bid_fill: np.ndarray  # execution only: bid after latency
    ask_fill: np.ndarray  # execution only: ask after latency
    fill_ok: np.ndarray
    trade_start: int      # first second allowed to open
    trade_end: int        # last second allowed to open
    flat_by: int          # positions are closed at this second
    source: str = 'native'

    def __len__(self):
        return len(self.mid)


def captures():
    catalog = json.loads((CATALOG / 'manifest.json').read_text())
    rows = {}
    for x in catalog['captures']:
        if x['status'] != 'COMPLETE':
            continue
        sel = x['entry']['selection']
        if sel.get('context_only'):
            continue
        rows.setdefault(sel['date'], []).append(x)
    return rows


def available_dates():
    """Dates with exactly one complete non-context capture (duplicates are excluded, not chosen)."""
    return sorted(d for d, v in captures().items() if len(v) == 1)


def _hm(text):
    h, m = text.split(':')
    return int(h) * 3600 + int(m) * 60


def load_day(date, config, calendar=None):
    rows = captures()[date]
    if len(rows) != 1:
        raise ValueError(f'Ambiguous capture for {date}')
    src = rows[0]
    path = Path(src['market'])
    if not path.is_absolute():
        path = ROOT / path
    q = pq.read_table(path / 'quotes.parquet', columns=['available_ns', 'bid_nano', 'ask_nano', 'valid', 'epoch']).to_pandas()
    t = q.available_ns.to_numpy(np.int64)
    if np.any(np.diff(t) < 0):
        raise ValueError('Unordered publications')
    t0 = int(pd.Timestamp(date, tz='UTC').value)
    flat_by = _hm(config['flat_by_utc'])
    n = flat_by + 1
    ends = t0 + (np.arange(n, dtype=np.int64) + 1) * NS
    lat = int(round(config['latency_ms'] * 1e6))
    good = q.valid.to_numpy(bool) & (q.bid_nano.to_numpy() > 0) & (q.ask_nano.to_numpy() > q.bid_nano.to_numpy()) & (q.epoch.to_numpy() >= 0)
    if calendar is not None:
        sec, inv = np.unique(t // NS, return_inverse=True)
        good &= ~calendar.closed(sec * NS)[inv]
    age = int(config['max_quote_age_seconds'] * NS)

    def asof(times):
        ix = np.searchsorted(t, times, 'right') - 1
        okk = ix >= 0
        ixc = np.clip(ix, 0, len(t) - 1)
        okk &= good[ixc] & (times - t[ixc] <= age)
        bid = np.where(okk, q.bid_nano.to_numpy()[ixc] / 1e9, np.nan)
        ask = np.where(okk, q.ask_nano.to_numpy()[ixc] / 1e9, np.nan)
        return okk, bid, ask, q.epoch.to_numpy()[ixc]

    ok, bid, ask, ep = asof(ends)
    fok, bf, af, fep = asof(ends + lat)
    fok &= ok & (fep == ep)
    selection = int(src['entry']['selection']['selection_available_ns'])
    start = max(_hm(config['trade_start_utc']), int(np.ceil((selection - t0) / NS)))
    return SecondTape(date=date, t0_ns=t0, mid=(bid + ask) / 2, bid=bid, ask=ask, ok=ok,
                      bid_fill=bf, ask_fill=af, fill_ok=fok, trade_start=start,
                      trade_end=_hm(config['trade_end_utc']), flat_by=flat_by)
