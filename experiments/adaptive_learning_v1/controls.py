"""Exploratory follow-up controls after observing adaptive_learning_v1.

Distinguish recent feedback from a static calibration fitted on validation,
and examine coherent time/path corrections that preserve the frozen event
probabilities. These controls are post hoc on the same researched archive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.mechanical_lab.data import ROOT, digest
from experiments.loser_walkforward_v2.prepare import check, dump
from experiments.relative_episode_v1.loss import EVENTS, STATES, distribution_marginals
from experiments.relative_episode_v1.study import row_scores, summarize
from .learner import SemanticTilt
from .memory import SessionHistory
from .run import BoundedFeatures, STRATA, mixture_weights, snapshots


EVENT_INDEX = np.asarray([EVENTS.index(s[0]) for s in STATES])
NEW_VARIANTS = (
    'cal_validation_frozen', 'mix_validation_frozen', 'cal_expanding',
    'cal_both_preserve_event', 'conditional_both_preserve_event',
)


def preserve_event_mass(adapted, frozen):
    """Retain adapted P(state | event), restoring frozen P(event) exactly.

    This protects NONE/DEEP/EXTEND probabilities, including conditional
    DEEP-vs-EXTEND direction. It does not preserve the finer event/time mass.
    Every adapted event must have positive probability to define its shape.
    """
    q, p = np.asarray(adapted, float), np.asarray(frozen, float)
    if q.ndim != 2 or q.shape != p.shape:
        raise ValueError('adapted and frozen must be matching 2D state distributions')
    qe = distribution_marginals(q)['event']
    pe = distribution_marginals(p)['event']
    if np.any(qe <= 0):
        raise ValueError('Each adapted event needs positive mass to define its conditional shape')
    return q * (pe / qe)[:, EVENT_INDEX]


def first_eligible(frame):
    """Select first issuance before checking labels, never replace unknowns."""
    first = frame.sort_values(['t_ns', 'origin_id'], kind='stable').drop_duplicates('episode_id')
    allowed = first.split.isin(('validation', 'test')) & first.known & ~first.excluded_main
    return first.index[allowed].to_numpy(np.int64)


def segment_catalog(frame):
    """Use the main memory's weekday/exclusion/contract continuity contract."""
    memory = SessionHistory(frame)
    segments, reasons, starts = {}, {}, {}
    for day in sorted(frame.ordinary_session_date.unique()):
        midnight = int(pd.Timestamp(day, tz='UTC').value)
        h = memory.history(midnight, day, 'both')
        previous = h['previous_day']
        if previous is None:
            segment = len(starts)
            starts[segment] = day
        else:
            segment = segments[previous]
        segments[day] = segment
        reasons[day] = h['reset_reason']
    return segments, reasons, starts


def expanding_indices(frame, first, segments, day, clock):
    """Only released first episodes in the query's contiguous session segment."""
    js = np.asarray(first, dtype=np.int64)
    same_segment = frame.ordinary_session_date.iloc[js].map(segments).eq(segments[day]).to_numpy()
    mature = frame.release_ns.iloc[js].to_numpy(np.int64) < int(clock)
    return js[same_segment & mature]


def stratum_counts(frame, history):
    return {(scale, phase): int((frame.scale.iloc[history].eq(scale)
                                & frame.phase.iloc[history].eq(phase)).sum())
            for scale, phase in STRATA}


def admitted_queries(frame, history, query, status, minimum_stratum=20):
    counts = stratum_counts(frame, history)
    episodes = set(frame.episode_id.iloc[history])
    reasons = np.asarray([
        status if status != 'FITTED' else
        'QUERY_EPISODE_IN_HISTORY' if frame.episode_id.iloc[i] in episodes else
        'STRATUM_SUPPORT' if counts[(frame.scale.iloc[i], frame.phase.iloc[i])] < minimum_stratum else ''
        for i in query
    ])
    return reasons == '', reasons, counts


def restored_transform(receipt):
    transform = BoundedFeatures()
    transform.columns = list(receipt['columns'])
    transform.median = np.asarray(receipt['median'], float)
    transform.std = np.asarray(receipt['std'], float)
    if receipt['fit_source'] != 'original training split only':
        raise ValueError('Require original training-only fixed transform')
    return transform


def _fit_calibration(base, x, y, js, cfg):
    if len(js) < max(cfg['minimum_weight'], cfg['minimum_effective_n']):
        return None, 'INSUFFICIENT_SUPPORT'
    model = SemanticTilt().fit(base[js], x[js, :4], y[js], prior_mass=cfg['prior_mass'],
                               max_iter=cfg['max_iter'])
    return model, 'FITTED' if model.fit_receipt_['converged'] else 'OPTIMIZER_REJECTED'


def run(source, output):
    started = time.perf_counter()
    source = Path(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    main_manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    main_hashes = dict(main_manifest['artifacts'])
    main_hashes['manifest.json'] = digest(source / 'manifest.json')
    for name, expected in main_hashes.items():
        check(source / name, expected)
    main_protocol = json.loads((source / 'protocol.json').read_text(encoding='utf-8'))
    cfg = main_protocol['config']
    f = pd.read_parquet(source / 'observations.parquet')
    x = restored_transform(json.loads((source / 'features.json').read_text(encoding='utf-8'))).transform(f)
    y = f.state_index.to_numpy(int)
    known = f.known.to_numpy(bool)
    original_source = Path(main_protocol['source'])
    original_manifest = json.loads((original_source / 'manifest.json').read_text(encoding='utf-8'))
    check(original_source / 'manifest.json', main_protocol['source_manifest_sha256'])
    for name in ('observations.parquet', 'predictions.npz'):
        check(original_source / name, original_manifest['artifacts'][name])
    original_frame = pd.read_parquet(original_source / 'observations.parquet', columns=['origin_id', 'horizon'])
    take = original_frame.horizon.eq(300).to_numpy()
    if not np.array_equal(original_frame.loc[take, 'origin_id'], f.origin_id):
        raise ValueError('Source expert forecasts do not align with main origins')
    with np.load(original_source / 'predictions.npz') as z:
        experts = np.stack([z[name][take] for name in cfg['experts']], axis=1)
    with np.load(source / 'predictions.npz') as z:
        reference = {name: z[name].copy() for name in
                     ('frozen_path', 'frozen_pool', 'cal_both', 'conditional_both', 'mix_both')}
    base, pool = reference['frozen_path'], reference['frozen_pool']
    predictions = {name: (pool if name.startswith('mix_') else base).copy() for name in NEW_VARIANTS}
    predictions['cal_both_preserve_event'] = preserve_event_mass(reference['cal_both'], base)
    predictions['conditional_both_preserve_event'] = preserve_event_mass(reference['conditional_both'], base)
    first = first_eligible(f)
    segments, reset_reasons, segment_starts = segment_catalog(f)
    test = f.split.eq('test') & ~f.excluded_main
    first_test_day = min(f.loc[test, 'ordinary_session_date'])
    static_clock = int(pd.Timestamp(first_test_day, tz='UTC').value)
    static_history = first[(f.split.iloc[first].eq('validation')
                            & f.release_ns.iloc[first].lt(static_clock)).to_numpy()]
    test_queries = np.flatnonzero(test.to_numpy())
    updates, receipts, coefficients, fit_history = [], [], {}, {}

    def record(variant, key, clock, day, js, query, status, model=None, mix=None, segment=None):
        eligible, reasons, counts = admitted_queries(f, js, query, status, cfg['minimum_query_stratum_episodes'])
        fit_history[key] = js.copy()
        if model is not None:
            coefficients[key] = model.theta_.copy()
        r = model.fit_receipt_ if model is not None else {}
        update = dict(variant=variant, snapshot_id=key, snapshot_ns=int(clock), market_day=day,
                      segment=segment, status=status, fit_rows=len(js), weight_sum=float(len(js)),
                      effective_n=float(len(js)), max_feedback_ns=int(f.release_ns.iloc[js].max()) if len(js) else -1,
                      stratum_counts=json.dumps({f'{s}/{p}': n for (s, p), n in counts.items()}))
        update.update({f'fit_{k}': v for k, v in r.items() if isinstance(v, (int, float, str, bool))})
        if mix is not None:
            update.update({f'w_{expert}': float(w) for expert, w in zip(cfg['experts'], mix)})
        updates.append(update)
        admitted = query[eligible]
        if len(admitted):
            if mix is not None:
                predictions[variant][admitted] = np.einsum('nek,e->nk', experts[admitted], mix)
            else:
                predictions[variant][admitted] = model.predict_proba(base[admitted], x[admitted, :4])
        for at, i in enumerate(query):
            receipts.append(dict(variant=variant, snapshot_id=key, snapshot_ns=int(clock),
                origin_id=f.origin_id.iloc[i], t_ns=int(f.t_ns.iloc[i]), date=f.date.iloc[i],
                market_day=f.ordinary_session_date.iloc[i], adapted=bool(eligible[at]),
                fallback_reason=reasons[at], fit_rows=len(js),
                max_feedback_ns=update['max_feedback_ns'],
                stratum_episodes=counts[(f.scale.iloc[i], f.phase.iloc[i])]))

    with threadpool_limits(limits=1):
        static_model, status = _fit_calibration(base, x, y, static_history, cfg)
        record('cal_validation_frozen', 'cal_validation_frozen', static_clock, first_test_day,
               static_history, test_queries, status, model=static_model)
        mix = np.full(len(cfg['experts']), 1 / len(cfg['experts']))
        mix_status = 'INSUFFICIENT_SUPPORT'
        if len(static_history) >= max(cfg['minimum_weight'], cfg['minimum_effective_n']):
            scores = np.column_stack([row_scores(experts[static_history, j], y[static_history])['structured_loss']
                                      for j in range(len(cfg['experts']))])
            mix = mixture_weights(scores, np.ones(len(static_history)), cfg['prior_mass'])
            mix_status = 'FITTED'
        record('mix_validation_frozen', 'mix_validation_frozen', static_clock, first_test_day,
               static_history, test_queries, mix_status, mix=mix)
        for snapshot_number, (day, clock, query) in enumerate(snapshots(f, cfg['update_hours_utc'])):
            js = expanding_indices(f, first, segments, day, clock)
            model, status = _fit_calibration(base, x, y, js, cfg)
            record('cal_expanding', f'cal_expanding_{snapshot_number:04d}', clock, day,
                   js, query, status, model=model, segment=segments[day])
            if snapshot_number % 35 == 34:
                print(json.dumps({'control': 'cal_expanding', 'snapshots': snapshot_number + 1,
                                  'day': day, 'elapsed_seconds': round(time.perf_counter() - started, 2)}), flush=True)

    protocol = {
        'status': 'POST_HOC_EXPLORATORY_CONTROLS', 'main_source': str(source),
        'main_manifest_sha256': main_hashes['manifest.json'], 'config': cfg,
        'variants': list(NEW_VARIANTS), 'target_changed': False,
        'motivation': 'Added after observing study_v1; distinguish recency from static calibration and preserve first-event probabilities.',
        'evidence_boundary': 'Same previously researched archive; neither a predeclared main-grid result nor a blind confirmation.',
        'validation_frozen': 'First-issued known validation episodes released strictly before first test-day UTC midnight; fit once and transfer unchanged through every test contract. No backward validation predictions.',
        'validation_frozen_clock_ns': static_clock, 'validation_history_rows': len(static_history),
        'expanding': 'All first-issued known out-of-training episodes released strictly before 2-hour snapshot, since current segment start; reset at contract change, missing previous weekday or excluded day.',
        'segments': {day: dict(segment=segments[day], start=segment_starts[segments[day]],
                               reset_reason=reset_reasons[day]) for day in segments},
        'support': 'Unit weights; >=40 total rows/ESS and >=20 rows/ESS per query stratum; query episode in history falls back.',
        'event_preserving_projection': 'q(state|event) * frozen P(event); preserves NONE/DEEP/EXTEND, not finer event/time probabilities. Uses only issued forecasts, no future outcome.',
        'feature_transform': 'Restored main features.json; no new preprocessing fit.',
        'comparison': 'All issued test forecasts, same rows and fixed weight one, fallback included; exploratory paired-day bootstrap intervals.',
    }
    dump(output / 'protocol.json', protocol)
    np.savez_compressed(output / 'predictions.npz', **predictions)
    np.savez_compressed(output / 'coefficients.npz', **coefficients)
    np.savez_compressed(output / 'fit_history.npz', **fit_history)
    pd.DataFrame(updates).to_parquet(output / 'updates.parquet', index=False)
    pd.DataFrame(receipts).to_parquet(output / 'receipts.parquet', index=False)
    combined = {**reference, **predictions}
    metrics, daily = [], []
    for name, p in combined.items():
        splits = ('test',) if name.endswith('validation_frozen') else ('validation', 'test')
        for split in splits:
            keep = f.split.eq(split) & ~f.excluded_main
            metrics.append({**summarize(p[keep], f.loc[keep], name, split), 'horizon': 300})
            for day, part in f.loc[keep].groupby('date'):
                daily.append({**summarize(p[part.index], part, name, split), 'date': day, 'horizon': 300})
    pd.DataFrame(metrics).to_csv(output / 'metrics.csv', index=False)
    daily = pd.DataFrame(daily)
    daily.to_parquet(output / 'daily.parquet', index=False)
    pairs = [(v, 'frozen_pool' if v.startswith('mix_') else 'frozen_path') for v in NEW_VARIANTS]
    pairs += [('cal_both', 'cal_validation_frozen'), ('mix_both', 'mix_validation_frozen'),
              ('cal_expanding', 'cal_validation_frozen'), ('cal_both', 'cal_expanding'),
              ('cal_both_preserve_event', 'cal_both'), ('conditional_both_preserve_event', 'conditional_both')]
    rng = np.random.default_rng(cfg['seed'] + 1)
    contrasts = []
    for variant, baseline in pairs:
        a = daily.loc[daily.variant.eq(variant) & daily.split.eq('test')].set_index('date')
        b = daily.loc[daily.variant.eq(baseline) & daily.split.eq('test')].set_index('date')
        for metric in ('structured_loss', 'transition_nll', 'depth_rps', 'extension_rps', 'conditional_transition_nll'):
            difference = (a[metric] - b[metric]).dropna().to_numpy()
            bootstrap = difference[rng.integers(0, len(difference), (1999, len(difference)))].mean(1)
            contrasts.append(dict(variant=variant, baseline=baseline, metric=metric, days=len(difference),
                mean_difference=float(difference.mean()), interval_low=float(np.quantile(bootstrap, .025)),
                interval_high=float(np.quantile(bootstrap, .975)), improved_days=int((difference < 0).sum())))
    dump(output / 'contrasts.json', contrasts)
    event_error = {name: float(np.max(np.abs(distribution_marginals(predictions[name])['event']
                                             - distribution_marginals(base)['event'])))
                   for name in NEW_VARIANTS if name.endswith('preserve_event')}
    u, r = pd.DataFrame(updates), pd.DataFrame(receipts)
    diagnostics = dict(
        event_preservation_max_abs_error=event_error,
        all_feedback_strictly_before_snapshot=bool((u.max_feedback_ns < u.snapshot_ns).all()),
        all_predictions_at_or_after_snapshot=bool((r.t_ns >= r.snapshot_ns).all()),
        fit_status_counts={str(k): int(v) for k, v in u.groupby(['variant', 'status']).size().items()},
        adaptation_counts={str(k): int(v) for k, v in r.groupby(['variant', 'adapted']).size().items()},
        validation_static_unchanged_before_test=all(np.array_equal(predictions[name][~test],
            (pool if name.startswith('mix_') else base)[~test]) for name in NEW_VARIANTS if name.endswith('validation_frozen')),
        elapsed_seconds=time.perf_counter() - started,
    )
    for name, expected in main_hashes.items():
        check(source / name, expected)
    diagnostics['all_main_artifact_hashes_unchanged'] = True
    dump(output / 'diagnostics.json', diagnostics)
    dump(output / 'manifest.json', dict(status='POST_HOC_ADAPTATION_CONTROLS_COMPLETE',
        main_manifest_sha256=main_hashes['manifest.json'],
        implementation={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__),
            *[Path(__file__).with_name(n) for n in ('run.py', 'memory.py', 'learner.py')],
            ROOT / 'experiments/relative_episode_v1/loss.py', ROOT / 'experiments/relative_episode_v1/study.py']},
        artifacts={p.name: digest(p) for p in output.iterdir() if p.is_file()}))
    print(json.dumps({'controls_output': str(output), 'elapsed_seconds': round(time.perf_counter() - started, 2)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='research_results/adaptive_learning_v1/study_v1')
    parser.add_argument('--out', default='research_results/adaptive_learning_v1/study_v1/controls_v1')
    args = parser.parse_args()
    run(ROOT / args.source, ROOT / args.out)


if __name__ == '__main__':
    main()
