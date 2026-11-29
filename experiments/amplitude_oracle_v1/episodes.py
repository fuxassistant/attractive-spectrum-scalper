"""Native GC BBO and fixed-clock candidates observed strictly on their prefixes.

Each scale uses its older half to establish fixed edges, then measures subsequent
visits in its newer half. Elapsed time is real time; price sampling is as-of
each whole UTC second. Repeated native timestamps are kept for execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date as Date
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.scenario_lab_v1.tape import CATALOG, NS, ROOT
from spectrum.market.calendar import MarketCalendar

DEVELOPMENT_END = "2026-05-01"


@dataclass
class NativeDay:
    date: str
    symbol: str
    selection_ns: int
    t_ns: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    segment: np.ndarray
    epoch: np.ndarray
    admission_ns: np.ndarray
    admission_ok: np.ndarray
    admission_epoch: np.ndarray
    max_gap_s: float
    source: str
    source_sha256: str


@lru_cache(maxsize=1)
def _development_catalog():
    manifest = json.loads((CATALOG / "manifest.json").read_bytes())
    training = json.loads((CATALOG / "training_catalog.json").read_bytes())
    keys = {row["key"] for row in training["captures"] if row["eligible"]}
    overlay = ROOT / ".local_archive/research-2026-10-26/reports/full_mbo_v1/audit_20261016/training_admission_overlay.json"
    if overlay.is_file():
        keys &= {row["key"] for row in json.loads(overlay.read_bytes())["captures"] if row["audit_eligible"]}
    by_date = {}
    for row in manifest["captures"]:
        sel = row["entry"]["selection"]
        if sel["date"] >= DEVELOPMENT_END or sel["context_only"] or row["status"] != "COMPLETE":
            continue
        by_date.setdefault(sel["date"], []).append(row)
    return {d: rows[0] for d, rows in by_date.items()
            if len(rows) == 1 and rows[0]["key"] in keys}


def development_days() -> list[str]:
    return sorted(_development_catalog())


def _segments(t, bid, ask, valid, epoch, max_gap_s, calendar):
    good = valid & (bid > 0) & (ask > bid) & (epoch >= 0)
    sec = t // NS
    grid = np.arange(sec[0], sec[-1]+1, dtype=np.int64)
    good &= ~calendar.closed(grid * NS)[sec-grid[0]]
    breaks = np.ones(len(t), dtype=bool)
    breaks[1:] = (~good[:-1] | (np.diff(t) > max_gap_s*NS) | (epoch[1:] != epoch[:-1]))
    return np.where(good, np.cumsum(good & breaks, dtype=np.int32), -1).astype(np.int32)


def load_native(date: str, max_gap_s: float = 5) -> NativeDay:
    if Date.fromisoformat(date).isoformat() >= DEVELOPMENT_END:
        raise ValueError("Development data must predate 2026-05-01")
    if not 0 < max_gap_s <= 60:
        raise ValueError("max_gap_s must be in (0, 60]")
    src = _development_catalog()[date]
    sel = src["entry"]["selection"]
    path = ROOT / src["market"] / "quotes.parquet"
    cols = ["available_ns", "bid_nano", "ask_nano", "valid", "epoch"]
    q = pq.read_table(path, columns=cols)
    if any(q[c].null_count for c in cols):
        raise ValueError(f"Null native quote metadata: {path}")
    t = q["available_ns"].to_numpy()
    if not len(t) or np.any(t[1:] < t[:-1]):
        raise ValueError(f"Empty/unordered native BBO: {path}")
    bid, ask = q["bid_nano"].to_numpy() / NS, q["ask_nano"].to_numpy() / NS
    ep = q["epoch"].to_numpy()
    seg = _segments(t, bid, ask, q["valid"].to_numpy(), ep, max_gap_s, MarketCalendar())
    adm = pq.read_table(ROOT / src["features"] / "features.parquet",
                        columns=["available_ns", "epoch", "entry_allowed"]).to_pandas()
    # Publication lag may reorder neighbouring second records. Evaluate the most
    # recently published eligibility record, retaining source order on ties.
    adm = adm.sort_values("available_ns", kind="stable")
    return NativeDay(date, sel["symbol"], int(sel["selection_available_ns"]), t,
                     bid, ask, seg, ep, adm.available_ns.to_numpy(), adm.entry_allowed.to_numpy(),
                     adm.epoch.to_numpy(), max_gap_s, str(path), src["market_payloads"]["quotes.parquet"])


def _minute(text):
    h, m = map(int, text.split(":"))
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError("Expected 00:00 through 23:59")
    return h*3600 + m*60


def _visits(z):
    # Re-arm a near-edge contact only after price has been inside the corridor.
    # A one-second jump across a band without a sampled contact is not a visit.
    low_armed, high_armed = False, False
    last = half = low_visits = high_visits = 0
    center_side = center_crossings = 0
    low_last = high_last = -1
    for i, p in enumerate(z):
        # Deadband counts only movement from one side of the centre to the other.
        observed_side = -1 if p <= .4 else 1 if p >= .6 else 0
        if observed_side:
            center_crossings += int(center_side != 0 and center_side != observed_side)
            center_side = observed_side
        low_armed |= p >= .35
        high_armed |= p <= .65
        side = 0
        if low_armed and -.15 <= p <= .15:
            low_armed, side = False, -1
            low_visits += 1
            low_last = i
        elif high_armed and .85 <= p <= 1.15:
            high_armed, side = False, 1
            high_visits += 1
            high_last = i
        if side:
            half += int(last != 0 and side != last)
            last = side
    return dict(iterations=half//2, half_crossings=half, center_crossings=center_crossings,
                low_edge_fraction=np.mean((z>=-.15)&(z<=.15)),
                high_edge_fraction=np.mean((z>=.85)&(z<=1.15)), low_visits=low_visits,
                high_visits=high_visits, low_visit_age_s=len(z)-1-low_last if low_last >= 0 else np.nan,
                high_visit_age_s=len(z)-1-high_last if high_last >= 0 else np.nan)


def make_origins(day: NativeDay, scales_s=(180, 360, 540), stride_s=60,
                 start_utc="07:00", end_utc="20:00") -> pd.DataFrame:
    """One row per (scheduled decision, scale); unsupported proposals retained.

    Formation uses the first half's 1s samples, including its start and
    excluding the midpoint. The observation half includes its last endpoint.
    A contiguous native segment is required from the first to final sample.
    """
    start, end = _minute(start_utc), _minute(end_utc)
    scales_s = tuple(scales_s)
    if (start > end or stride_s < 1 or not scales_s or len(set(scales_s)) != len(scales_s)
            or any(s < 4 or s % 2 for s in scales_s)):
        raise ValueError("Invalid grid/scale configuration")
    t0 = pd.Timestamp(day.date, tz="UTC").value
    grid = t0 + np.arange(end + 1, dtype=np.int64)*NS
    ix = np.searchsorted(day.t_ns, grid, side="right")-1
    ic = np.maximum(ix, 0)
    support = (ix >= 0) & (grid - day.t_ns[ic] <= day.max_gap_s * NS)
    seg = np.where(support, day.segment[ic], -1)
    midpoint = (day.bid[ic]+day.ask[ic])/2
    ai = np.searchsorted(day.admission_ns, grid, side="right")-1
    ac = np.maximum(ai, 0)
    admitted = ((ai >= 0) & (grid-day.admission_ns[ac] <= 2*NS) &
                day.admission_ok[ac] & (day.admission_epoch[ac] == day.epoch[ic]))
    rows = []
    origins = np.arange(start, end+1, stride_s)
    utc = pd.to_datetime(grid[origins], unit="ns", utc=True)
    clocks = {}
    for prefix, tz in (("ny", "America/New_York"), ("london", "Europe/London"), ("shanghai", "Asia/Shanghai")):
        local = utc.tz_convert(tz)
        clocks[prefix+"_local_second"] = np.asarray(local.hour*3600 + local.minute*60 + local.second)
    for i, s in enumerate(origins):
        for scale in scales_s:
            why = "OK"
            if grid[s] < day.selection_ns:
                why = "CONTRACT_NOT_SELECTED"
            elif seg[s] < 0:
                why = "NO_NATIVE_QUOTE"
            elif not admitted[s]:
                why = "ENTRY_NOT_ADMITTED"
            elif s < scale or seg[s-scale] != seg[s] or (seg[s-scale:s+1] != seg[s]).any():
                why = "UNSUPPORTED_HISTORY"
            row = dict(date=day.date, symbol=day.symbol, decision_ns=grid[s], quote_index=ix[s],
                       segment=seg[s], scale_s=scale, mid=np.nan, spread=np.nan, lower=np.nan,
                       upper=np.nan, width=np.nan, iterations=np.nan, half_crossings=np.nan,
                       low_visits=np.nan, high_visits=np.nan, low_visit_age_s=np.nan,
                       high_visit_age_s=np.nan, position_frac=np.nan, low_shift_frac=np.nan,
                       high_shift_frac=np.nan, width_change_frac=np.nan, center_shift_frac=np.nan,
                       outside_fraction=np.nan, path_efficiency=np.nan, center_crossings=np.nan,
                       low_edge_fraction=np.nan, high_edge_fraction=np.nan)
            row.update({name: vals[i] for name, vals in clocks.items()})
            if why == "OK":
                first = midpoint[s-scale:s-scale//2]
                second = midpoint[s-scale//2:s+1]
                low, high = first.min(), first.max()
                width = high-low
                row.update(mid=midpoint[s], spread=day.ask[ic[s]]-day.bid[ic[s]], lower=low, upper=high, width=width)
                if width > 0:
                    z = (second-low)/width
                    bottom, top = z.min(), z.max()-1
                    travel = np.abs(np.diff(second)).sum()
                    row.update(_visits(z), position_frac=z[-1], low_shift_frac=bottom,
                               high_shift_frac=top, width_change_frac=top-bottom,
                               center_shift_frac=(top+bottom)/2, outside_fraction=np.mean((z<0)|(z>1)),
                               path_efficiency=abs(second[-1]-second[0])/travel if travel else 0.)
                else:
                    why = "ZERO_WIDTH"
            row.update(eligible=why == "OK", admission_reason=why)
            rows.append(row)
    return pd.DataFrame.from_records(rows)
