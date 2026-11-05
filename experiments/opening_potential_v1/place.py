"""Causal, absolute-price visit memory used by opening-potential research.

This is a fixed $1/oz price grid, not inferred supply/demand zones. Native BBO
provides exact supported piecewise-constant dwell. A macro visit starts on an
observed midpoint contact and finishes only after a $1 departure beyond the
bin. Repeated $.2-hysteresis exits inside that approach remain micro events.
Only completion publications credit passage/rejection outcomes. Invalid quotes,
epoch changes, >30s support expiry and file boundaries censor open visits.

Two windows mean current plus previous admitted weekday, and current plus up
to four admitted weekdays. Missing weekdays and contract changes reset history.
Weekends may be crossed but their unobserved time stays explicitly unknown.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Sequence

import numpy as np
import pandas as pd
from numba import njit

NS = 1_000_000_000
WIDTH = NS
HYSTERESIS = NS // 5
AWAY = NS
MAX_GAP = 30 * NS
RAW_FIELDS = ('mid_dwell_s', 'bid_dwell_s', 'ask_dwell_s', 'arrivals',
    'present_at_restart', 'jump_over', 'censored', 'pass_up', 'pass_down',
    'reject_up', 'reject_down', 'completed', 'duration_sum_s',
    'visit_dwell_sum_s', 'return_sum_s', 'return_count', 'micro_exits',
    'entry_up', 'entry_down')
LEDGER_FIELDS = ('bin_nano', 'entry_ns', 'complete_ns', 'incoming', 'outgoing',
                 'dwell_ns', 'duration_ns', 'return_gap_ns', 'micro_exits')


@dataclass
class PreparedPlaceDay:
    """Compact pickleable final state; no raw past quote tape is retained."""
    date: str
    contract: str
    start_ns: int
    end_ns: int
    base_bin: int
    totals: np.ndarray
    last_presence_ns: np.ndarray
    observed_ns: int
    last_unknown_ns: int
    ledger: np.ndarray
    receipt: dict

    def area(self, bin_nano: int) -> dict:
        k = int(bin_nano // WIDTH - self.base_bin)
        values = self.totals[k] if 0 <= k < len(self.totals) else np.zeros(len(RAW_FIELDS))
        return {'price_low': bin_nano / NS, 'price_high': (bin_nano + WIDTH) / NS,
                **dict(zip(RAW_FIELDS, values.tolist())),
                'visits': self.ledger[self.ledger[:, 0] == bin_nano].tolist()}


@njit(cache=True)
def _scan(qt, bid, ask, good, epoch, queries, query_bins, base, nbin):
    a = np.zeros((nbin, len(RAW_FIELDS)), np.float64)
    last = np.full(nbin, -1, np.int64)
    last_complete = np.full(nbin, -1, np.int64)
    active = np.zeros(nbin, np.int8)
    incoming = np.zeros(nbin, np.int8)
    birth = np.zeros(nbin, np.int64)
    vdwell = np.zeros(nbin, np.int64)
    return_gap = np.full(nbin, -1, np.int64)
    micro = np.zeros(nbin, np.int8)
    nmicro = np.zeros(nbin, np.int64)
    active_bins = np.empty(nbin, np.int64)
    nactive = 0
    # These dummy values establish an integer-only typed ledger, then are removed.
    ledger = [(0, 0, 0, 0, 0, 0, 0, 0, 0)]
    ledger.pop()
    out = np.zeros((len(queries), len(RAW_FIELDS)), np.float64)
    presence = np.full(len(queries), -1, np.int64)
    support = np.zeros((len(queries), 3), np.int64)
    ongoing = np.zeros((len(queries), 5), np.float64)
    j = -1
    cursor = qt[0]
    known = 0
    unknown = qt[0]
    for qi in range(len(queries) + 1):
        end = queries[qi] if qi < len(queries) else max(qt[-1], queries[-1] if len(queries) else qt[-1])
        while True:
            is_quote = j + 1 < len(qt) and qt[j + 1] <= end
            t = qt[j + 1] if is_quote else end
            if j >= 0 and good[j]:
                until = min(t, qt[j] + MAX_GAP)
                dt = max(0, until - cursor)
                if dt:
                    b = ((bid[j] + ask[j]) // 2) // WIDTH - base
                    a[b, 0] += dt / NS
                    a[bid[j] // WIDTH - base, 1] += dt / NS
                    a[ask[j] // WIDTH - base, 2] += dt / NS
                    if active[b]:
                        vdwell[b] += dt
                    known += dt
                    last[b] = until
                if t > qt[j] + MAX_GAP:
                    for z in range(nactive):
                        b = active_bins[z]
                        a[b, 6] += 1
                        active[b] = 0
                    nactive = 0
                    unknown = t
            elif t > cursor:
                unknown = t
            cursor = t
            if not is_quote:
                break
            k = j + 1
            continuous = (j >= 0 and good[j] and good[k] and epoch[j] == epoch[k]
                          and qt[k] - qt[j] <= MAX_GAP)
            if not continuous:
                for z in range(nactive):
                    b = active_bins[z]
                    a[b, 6] += 1
                    active[b] = 0
                nactive = 0
                unknown = t
            if good[k]:
                mid = (bid[k] + ask[k]) // 2
                b = mid // WIDTH - base
                previous = (bid[j] + ask[j]) // 2 if j >= 0 else mid
                if continuous:
                    old = previous // WIDTH - base
                    if old != b:
                        for jump in range(min(old, b) + 1, max(old, b)):
                            a[jump, 5] += 1
                    z = 0
                    while z < nactive:
                        c = active_bins[z]
                        lo = (base + c) * WIDTH
                        hi = lo + WIDTH
                        small_exit = 1 if mid >= hi + HYSTERESIS else -1 if mid <= lo - HYSTERESIS else 0
                        if micro[c] and small_exit:
                            a[c, 16] += 1
                            nmicro[c] += 1
                            micro[c] = 0
                        big_exit = 1 if mid >= hi + AWAY else -1 if mid <= lo - AWAY else 0
                        if big_exit:
                            inc = incoming[c]
                            duration = t - birth[c]
                            ledger.append((lo, birth[c], t, int(inc), big_exit,
                                           vdwell[c], duration, return_gap[c], nmicro[c]))
                            if inc:
                                col = 7 if inc == 1 and big_exit == 1 else 8 if inc == -1 and big_exit == -1 else 9 if big_exit == 1 else 10
                                a[c, col] += 1
                                a[c, 11] += 1
                                a[c, 12] += duration / NS
                                a[c, 13] += vdwell[c] / NS
                                if return_gap[c] >= 0:
                                    a[c, 14] += return_gap[c] / NS
                                    a[c, 15] += 1
                            else:
                                a[c, 6] += 1
                            last_complete[c] = t
                            active[c] = 0
                            nactive -= 1
                            active_bins[z] = active_bins[nactive]
                        else:
                            z += 1
                if not active[b]:
                    active[b] = 1
                    active_bins[nactive] = b
                    nactive += 1
                    birth[b] = t
                    vdwell[b] = 0
                    nmicro[b] = 0
                    incoming[b] = 1 if continuous and previous < (base + b) * WIDTH else -1 if continuous and previous >= (base + b + 1) * WIDTH else 0
                    a[b, 3 if incoming[b] else 4] += 1
                    if incoming[b]:
                        a[b, 17 if incoming[b] == 1 else 18] += 1
                    return_gap[b] = t - last_complete[b] if last_complete[b] >= unknown else -1
                micro[b] = 1
                last[b] = t
            j = k
        if qi < len(queries):
            b = query_bins[qi] - base
            if 0 <= b < nbin:
                out[qi] = a[b]
                presence[qi] = last[b]
                if active[b]:
                    ongoing[qi, 0] = 1
                    ongoing[qi, 1] = incoming[b]
                    ongoing[qi, 2] = (end - birth[b]) / NS
                    ongoing[qi, 3] = vdwell[b] / NS
                    ongoing[qi, 4] = nmicro[b]
            support[qi, 0] = known
            support[qi, 1] = unknown
            support[qi, 2] = int(j >= 0 and good[j] and end - qt[j] <= MAX_GAP)
    # A file boundary is not a witnessed exit. Never put these censors in earlier snapshots.
    for z in range(nactive):
        a[active_bins[z], 6] += 1
    return out, presence, support, ongoing, a, last, known, unknown, ledger


def _previous_weekday(day: str) -> str:
    previous = date.fromisoformat(day) - timedelta(days=1)
    while previous.weekday() >= 5:
        previous -= timedelta(days=1)
    return previous.isoformat()


def _history(history_days, current_date, contract):
    supplied = dict(history_days)
    if len(supplied) != len(history_days):
        raise ValueError('Duplicate history dates')
    selected = []
    expected = _previous_weekday(current_date)
    for _ in range(4):
        state = supplied.get(expected)
        if state is None or state.contract != contract:
            break
        if state.date != expected:
            raise ValueError('History date identity mismatch')
        selected.append(state)
        expected = _previous_weekday(expected)
    return selected


def _area_values(state, bin_number):
    k = int(bin_number - state.base_bin)
    if 0 <= k < len(state.totals):
        return state.totals[k], int(state.last_presence_ns[k])
    return np.zeros(len(RAW_FIELDS)), -1


def _ledger_index(ledger):
    return {int(b): ledger[ledger[:, 0] == b] for b in np.unique(ledger[:, 0])}


def extract_place_features(current_q: pd.DataFrame, origins: pd.DataFrame, *,
        current_date: str, contract: str,
        history_days: Sequence[tuple[str, PreparedPlaceDay]] = ()):
    """Return (origin-keyed feature frame, compact terminal state, audit receipt).

    Origins may be unsorted; their order and origin_id are preserved. Required
    prices are dollars/oz, clocks and native quote prices must remain integer.
    The fixed geometry deliberately has no fitted or future-range parameters.
    """
    needed = {'available_ns', 'bid_nano', 'ask_nano', 'valid', 'epoch'}
    if not needed <= set(current_q):
        raise ValueError('Native quote columns required')
    for name in ('available_ns', 'bid_nano', 'ask_nano', 'epoch'):
        if current_q[name].dtype.kind not in 'iu':
            raise ValueError('Integer native clocks/prices/epochs required')
    if not {'origin_id', 't_ns', 'side', 'extreme_price'} <= set(origins):
        raise ValueError('Origin identity, clock, side and extreme_price required')
    if origins.t_ns.dtype.kind not in 'iu':
        raise ValueError('Integer origin clocks required')
    if origins.origin_id.duplicated().any():
        raise ValueError('Duplicate origin identities')
    if not origins.side.isin([-1, 1]).all():
        raise ValueError('Origins need oriented side -1/+1')
    qt = current_q.available_ns.to_numpy(np.int64)
    bid = current_q.bid_nano.to_numpy(np.int64)
    ask = current_q.ask_nano.to_numpy(np.int64)
    ep = current_q.epoch.to_numpy(np.int64)
    if not len(qt) or np.any(np.diff(qt) < 0):
        raise ValueError('Nonempty publication-order tape required')
    if 't_ns' in current_q and (current_q.t_ns.dtype.kind not in 'iu' or (current_q.available_ns < current_q.t_ns).any()):
        raise ValueError('Publication cannot precede integer source clock')
    good = current_q.valid.to_numpy(bool) & (bid > 0) & (ask > bid) & (ep >= 0)
    if not good.any():
        raise ValueError('At least one supported quote required')
    if len(origins) and origins.t_ns.min() < qt[0]:
        raise ValueError('Origin precedes supplied tape')
    terminal_ns = max(int(qt[-1]), int(origins.t_ns.max()) if len(origins) else int(qt[-1]))
    # Storage extent is not a feature. Changing future range cannot change earlier rows.
    base = int(min(bid[good].min(), ask[good].min()) // WIDTH) - 1
    upper = int(max(bid[good].max(), ask[good].max()) // WIDTH) + 1
    if upper - base > 100_000:
        raise ValueError('Implausibly large price extent')
    order = np.argsort(origins.t_ns.to_numpy(np.int64), kind='stable')
    oo = origins.iloc[order]
    times = oo.t_ns.to_numpy(np.int64)
    if 'extreme2' in oo:
        if oo.extreme2.dtype.kind not in 'iu':
            raise ValueError('Integer doubled extreme prices required')
        bins = oo.extreme2.to_numpy(np.int64) // (2 * WIDTH)
    else:
        prices = oo.extreme_price.to_numpy(float)
        if not np.isfinite(prices).all():
            raise ValueError('Finite extreme prices required')
        bins = np.rint(prices * NS).astype(np.int64) // WIDTH
    result = _scan(qt, bid, ask, good, ep, times, bins, base, upper - base + 1)
    raw, presence, support, ongoing, totals, last, known, unknown, entries = result
    ledger = np.asarray(entries, dtype=np.int64).reshape((-1, len(LEDGER_FIELDS)))
    history = _history(history_days, current_date, str(contract))
    if any(s.end_ns >= qt[0] for s in history):
        raise ValueError('History overlaps current tape or includes future data')
    indexes = [_ledger_index(s.ledger) for s in history]
    current_index = _ledger_index(ledger)
    rows = []
    for i, (_, origin) in enumerate(oo.iterrows()):
        t = int(times[i]); b = int(bins[i]); side = int(origin.side)
        p = float(origin.get('origin_price', origin.get('price2', np.nan) / (2 * NS)))
        row = {'origin_id': origin.origin_id,
               'place_bin_nano': b * WIDTH,
               'x_place_profile_origin_offset_oriented': side * (p - (b + .5)),
               'x_place_profile_current_quote_known': float(support[i, 2]),
               'x_place_order_ongoing': ongoing[i, 0],
               'x_place_order_ongoing_incoming_oriented': side * ongoing[i, 1],
               'x_place_order_ongoing_duration_s': ongoing[i, 2],
               'x_place_order_ongoing_dwell_s': ongoing[i, 3],
               'x_place_order_ongoing_micro_exits': ongoing[i, 4]}
        lo = b * WIDTH
        now_visits = current_index.get(lo, np.empty((0, len(LEDGER_FIELDS)), np.int64))
        # A visit that starts before origin but completes later contributes no finished outcome.
        now_visits = now_visits[now_visits[:, 2] <= t]
        for name, nhist in (('two', 1), ('week', 4)):
            past = history[:nhist]
            aggregate = raw[i].copy()
            last_seen = int(presence[i])
            known_ns = int(support[i, 0])
            active_span = t - int(qt[0])
            start = int(qt[0])
            visits = [now_visits]
            for h, state in enumerate(past):
                v, last_h = _area_values(state, b)
                aggregate += v
                last_seen = max(last_seen, last_h)
                known_ns += state.observed_ns
                active_span += state.end_ns - state.start_ns
                start = min(start, state.start_ns)
                visits.append(indexes[h].get(lo, np.empty((0, len(LEDGER_FIELDS)), np.int64)))
            pref = 'x_place_profile_' + name + '_'
            for k, field in enumerate(RAW_FIELDS[:3]):
                row[pref + field] = aggregate[k]
            row[pref + 'visited'] = float(last_seen >= 0)
            row[pref + 'age_s'] = (t - last_seen) / NS if last_seen >= 0 else np.nan
            row[pref + 'age_known'] = float(last_seen >= int(support[i, 1]) and last_seen >= int(qt[0]))
            row[pref + 'observed_s'] = known_ns / NS
            row[pref + 'within_files_coverage'] = known_ns / active_span if active_span else 0.
            row[pref + 'calendar_coverage'] = known_ns / (t - start) if t > start else 0.
            row[pref + 'missing_s'] = max(0, t - start - known_ns) / NS
            row[pref + 'days'] = float(1 + len(past))
            row[pref + 'dwell_fraction'] = aggregate[0] / (known_ns / NS) if known_ns else 0.
            row[pref + 'current_dwell_share'] = raw[i, 0] / aggregate[0] if aggregate[0] else 0.
            op = 'x_place_order_' + name + '_'
            for k in range(3, 7):
                row[op + RAW_FIELDS[k]] = aggregate[k]
            up, down = ((7, 8) if side == 1 else (8, 7))
            ru, rd = ((9, 10) if side == 1 else (10, 9))
            row[op + 'pass_with'] = aggregate[up]
            row[op + 'pass_against'] = aggregate[down]
            row[op + 'reject_with'] = aggregate[ru]
            row[op + 'reject_against'] = aggregate[rd]
            row[op + 'completed'] = aggregate[11]
            row[op + 'mean_duration_s'] = aggregate[12] / aggregate[11] if aggregate[11] else np.nan
            row[op + 'mean_dwell_s'] = aggregate[13] / aggregate[11] if aggregate[11] else np.nan
            row[op + 'mean_return_s'] = aggregate[14] / aggregate[15] if aggregate[15] else np.nan
            row[op + 'return_known_count'] = aggregate[15]
            row[op + 'micro_exits'] = aggregate[16]
            row[op + 'entry_with'] = aggregate[17 if side == 1 else 18]
            row[op + 'entry_against'] = aggregate[18 if side == 1 else 17]
            vv = np.concatenate(visits)
            vv = vv[vv[:, 3] != 0]
            if len(vv):
                vv = vv[np.argsort(vv[:, 2], kind='stable')]
            row[op + 'last_outgoing_oriented'] = side * vv[-1, 4] if len(vv) else np.nan
            row[op + 'last_pass'] = float(vv[-1, 3] == vv[-1, 4]) if len(vv) else np.nan
            row[op + 'last_dwell_s'] = vv[-1, 5] / NS if len(vv) else np.nan
            row[op + 'last_duration_s'] = vv[-1, 6] / NS if len(vv) else np.nan
            row[op + 'last_return_s'] = vv[-1, 7] / NS if len(vv) and vv[-1, 7] >= 0 else np.nan
            row[op + 'last_dwell_change_s'] = (vv[-1, 5] - vv[-2, 5]) / NS if len(vv) > 1 else np.nan
            row[op + 'last_duration_change_s'] = (vv[-1, 6] - vv[-2, 6]) / NS if len(vv) > 1 else np.nan
            row[op + 'last_return_change_s'] = (vv[-1, 7] - vv[-2, 7]) / NS if len(vv) > 1 and vv[-1, 7] >= 0 and vv[-2, 7] >= 0 else np.nan
            row[op + 'last_outgoing_change_oriented'] = side * (vv[-1, 4] - vv[-2, 4]) if len(vv) > 1 else np.nan
        rows.append(row)
    receipt = {'version': 'price_addressed_macro_v1', 'date': current_date,
        'contract': str(contract), 'quotes': len(qt), 'origins': len(origins),
        'bin_width_usd_oz': 1., 'micro_hysteresis_usd_oz': .2,
        'macro_departure_beyond_edge_usd_oz': 1., 'max_quote_age_s': 30.,
        'history_dates': [s.date for s in history], 'observed_s': known / NS,
        'elapsed_within_file_s': (int(qt[-1]) - int(qt[0])) / NS,
        'represented_span_s': (terminal_ns - int(qt[0])) / NS,
        'source_end_ns': int(qt[-1]), 'terminal_ns': terminal_ns,
        'mid_dwell_s': float(totals[:, 0].sum()),
        'bid_dwell_s': float(totals[:, 1].sum()),
        'ask_dwell_s': float(totals[:, 2].sum()),
        'ledger_rows': len(ledger), 'qualified_completed': int(totals[:, 11].sum()),
        'censored': int(totals[:, 6].sum()),
        'file_end_open_visits_censored': True,
        'entry_direction_zero': 'present at unsupported start; excluded from outcomes',
        'first_observed_approach': 'known entry may lack a pre-contact $1 separation; subsequent approaches require a completed departure',
        'query_area': 'fixed absolute bin containing frozen extreme; not an identified supply/demand zone',
        'support_clock': 'available_ns; int64 clocks and ledger'}
    state = PreparedPlaceDay(current_date, str(contract), int(qt[0]), terminal_ns,
        base, totals, last, int(known), int(unknown), ledger, receipt)
    frame = pd.DataFrame(rows)
    if len(frame):
        frame = frame.iloc[np.argsort(order)].reset_index(drop=True)
        numeric = [c for c in frame if c.startswith('x_place_')]
        frame[numeric] = frame[numeric].astype(np.float64)
    else:
        frame = pd.DataFrame({'origin_id': pd.Series(dtype='object')})
    return frame, state, receipt
