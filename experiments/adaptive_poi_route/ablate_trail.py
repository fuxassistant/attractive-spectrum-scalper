"""Retrospective decomposition after the main test. No policy selection or refit."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from .build import OUT
from .learn import daily_results, replay
from .replay import evaluate_arm


def extra_labels(x):
    def one_day(group):
        day, frame = group
        data = tape(day)
        traces = []
        for r in frame.itertuples():
            stop = r.edge - r.side * r.guard_distance
            trail = max(r.spread, r.median_minute_range)
            for arm, deadline, take, gap in (
                ('open_edge_clock', r.next_clock_ns, np.inf, None),
                ('open_edge_session', r.close_ns, np.inf, None),
                ('trail_edge_clock', r.next_clock_ns, np.inf, trail),
                ('take4_edge_session', r.close_ns, 4., None),
            ):
                result = evaluate_arm(data, r.signal_ns, r.side, deadline, stop=stop,
                                      take_distance=take, trail_gap=gap)
                traces.append(dict(candidate_id=r.candidate_id, day=day, split=r.split,
                                   arm=arm, side=r.side, signal_ns=r.signal_ns, **result))
        return traces

    with ThreadPoolExecutor(max_workers=3) as threads:
        return pd.DataFrame([r for day in threads.map(one_day, x.groupby('day')) for r in day])


def summarize(calendar, data, x):
    # Calendar incompleteness never suppresses the account's decisions on observed prefixes.
    # Break it out only *after* generating actions and their executable settlements.
    result = []
    indexed = data.set_index(['candidate_id', 'arm'], verify_integrity=True)
    for (split, arm), labels in data.groupby(['split', 'arm']):
        offers = x[x.split == split].sort_values(['signal_ns', 'candidate_id'])
        next_clock = arm.endswith('_clock')
        horizon = offers.next_clock_ns if next_clock else offers.close_ns
        available = offers.signal_ns + 100_000_000 < horizon
        ledger = replay(offers, indexed, np.where(available, arm, 'WAIT'))
        full = calendar[calendar.split == split]
        groups = {
            'all_audited': full.day,
            'complete_reference_and_session': full.loc[full.reference_complete & full.day_complete, 'day'],
            'supported_reference_partial_session': full.loc[full.reference_complete & ~full.day_complete, 'day'],
            'unsupported_reference': full.loc[~full.reference_complete, 'day'],
        }
        for coverage, days in groups.items():
            fills = ledger[ledger.day.isin(days)]
            every = labels[labels.day.isin(days)]
            daily = daily_results(fills, days)
            ranked = daily.net.dropna().sort_values(ascending=False)
            result.append(dict(
                split=split, arm=arm, calendar_coverage=coverage, audited_days=len(days),
                candidate_days=every.day.nunique(), candidates=len(every),
                all_candidate_known_fills=int(every.known.sum()),
                all_candidate_known_cash=every.pnl.sum(),
                one_position_entries=len(fills), unknown_entries=int((~fills.known.astype(bool)).sum()),
                days_with_unknown_settlement=int(daily.unknown.gt(0).sum()),
                known_fill_cash=fills.pnl.sum(), settled_days_cash=ranked.sum(),
                positive_settled_days=int((ranked > 0).sum()), cash_without_best_day=ranked.iloc[1:].sum(),
                cash_without_best_three_days=ranked.iloc[3:].sum(),
                **{f'account_{status.lower()}': int(fills.status.eq(status).sum())
                   for status in ('TAKE', 'STOP', 'TIME', 'TRAIL', 'GAP', 'ENTRY_GAP')},
            ))
    return pd.DataFrame(result)


def run():
    x = pd.read_parquet(OUT / 'candidates.parquet')
    y = pd.read_parquet(OUT / 'outcomes.parquet')
    coverage = pd.read_csv(OUT / 'coverage.csv')
    earlier = y[y.arm.isin(['trail_edge_session', 'edge_clock'])].copy()
    earlier.loc[earlier.arm == 'edge_clock', 'arm'] = 'take4_edge_clock'
    data = pd.concat([earlier, extra_labels(x)], ignore_index=True)
    assert len(data) == 6 * len(x)
    assert data.groupby('candidate_id').entry_px.nunique().le(1).all()
    summary = summarize(coverage, data, x)
    summary.to_csv(OUT / 'trail_ablation.csv', index=False)
    print(summary[summary.calendar_coverage == 'all_audited'][
        ['split', 'arm', 'one_position_entries', 'unknown_entries', 'known_fill_cash',
         'cash_without_best_three_days']].round(1).to_string(index=False), flush=True)


if __name__ == '__main__':
    run()
