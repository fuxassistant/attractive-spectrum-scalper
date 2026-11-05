"""Final bounded post-hoc checks of memory mass and shuffled conditional shape.

These three fixed controls use the same researched archive. Matching weight
mass matches the ridge coefficient, not the number of distinct observations
or their effective sample size. No new hyperparameter search is performed.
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
from experiments.relative_episode_v1.loss import distribution_marginals
from experiments.relative_episode_v1.study import summarize
from .learner import SemanticTilt
from .controls import first_eligible, preserve_event_mass, restored_transform
from .run import STRATA


NEW_VARIANTS = ('cal_validation_last2_frozen', 'cal_validation_matched_mass',
                'conditional_both_shuffled_preserve_event')


def weighted_strata(frame, indices, weights):
    result = {}
    for scale, phase in STRATA:
        selected = (frame.scale.iloc[indices].eq(scale) & frame.phase.iloc[indices].eq(phase)).to_numpy()
        w = weights[selected]
        mass = float(w.sum())
        result[(scale, phase)] = dict(rows=len(w), mass=mass, ess=mass * mass / float(w @ w) if mass else 0.)
    return result


def run(source, output):
    started = time.perf_counter()
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    old = source / 'controls_v1'
    hashes = {}
    for directory in (source, old):
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        for name, expected in manifest['artifacts'].items():
            check(directory / name, expected)
            hashes[str(directory / name)] = expected
        hashes[str(directory / 'manifest.json')] = digest(directory / 'manifest.json')
    protocol_main = json.loads((source / 'protocol.json').read_text(encoding='utf-8'))
    cfg = protocol_main['config']
    f = pd.read_parquet(source / 'observations.parquet')
    x = restored_transform(json.loads((source / 'features.json').read_text(encoding='utf-8'))).transform(f)
    y = f.state_index.to_numpy(int)
    test = f.split.eq('test') & ~f.excluded_main
    query = np.flatnonzero(test.to_numpy())
    first_test_day = min(f.loc[test, 'ordinary_session_date'])
    cutoff = int(pd.Timestamp(first_test_day, tz='UTC').value)
    first = first_eligible(f)
    validation = first[(f.split.iloc[first].eq('validation') & f.release_ns.iloc[first].lt(cutoff)).to_numpy()]
    validation_dates = sorted(f.ordinary_session_date.iloc[validation].unique())
    if len(validation_dates) < 2:
        raise ValueError('Two matured validation dates are required')
    last2 = validation[f.ordinary_session_date.iloc[validation].isin(validation_dates[-2:]).to_numpy()]
    if not len(last2):
        raise ValueError('Empty final two validation dates')
    with np.load(source / 'predictions.npz') as z:
        reference = {name: z[name].copy() for name in ('frozen_path', 'cal_both')}
        shuffled = z['conditional_both_shuffled'].copy()
    with np.load(old / 'predictions.npz') as z:
        reference.update({name: z[name].copy() for name in ('cal_both_preserve_event', 'conditional_both_preserve_event')})
    base = reference['frozen_path']
    predictions = {name: base.copy() for name in NEW_VARIANTS}
    predictions['conditional_both_shuffled_preserve_event'] = preserve_event_mass(shuffled, base)
    histories = {'cal_validation_last2_frozen': last2, 'cal_validation_matched_mass': validation}
    weights = {'cal_validation_last2_frozen': np.ones(len(last2)),
               'cal_validation_matched_mass': np.full(len(validation), len(last2) / len(validation))}
    coefficients, updates, receipts = {}, [], []
    with threadpool_limits(limits=1):
        for variant, indices in histories.items():
            w = weights[variant]
            mass = float(w.sum()); ess = mass * mass / float(w @ w)
            support = weighted_strata(f, indices, w)
            status, model = 'INSUFFICIENT_SUPPORT', None
            if mass >= cfg['minimum_weight'] and ess >= cfg['minimum_effective_n']:
                model = SemanticTilt().fit(base[indices], x[indices, :4], y[indices], w,
                    prior_mass=cfg['prior_mass'], max_iter=cfg['max_iter'])
                coefficients[variant] = model.theta_.copy()
                status = 'FITTED' if model.fit_receipt_['converged'] else 'OPTIMIZER_REJECTED'
            history_episodes = set(f.episode_id.iloc[indices])
            reasons = []
            for i in query:
                stratum = support[(f.scale.iloc[i], f.phase.iloc[i])]
                reasons.append(status if status != 'FITTED' else
                    'QUERY_EPISODE_IN_HISTORY' if f.episode_id.iloc[i] in history_episodes else
                    'STRATUM_SUPPORT' if min(stratum['mass'], stratum['ess']) < cfg['minimum_query_stratum_episodes'] else '')
            eligible = np.asarray(reasons) == ''
            if np.any(eligible):
                admitted = query[eligible]
                predictions[variant][admitted] = model.predict_proba(base[admitted], x[admitted, :4])
            update = dict(variant=variant, snapshot_id=variant, snapshot_ns=cutoff, status=status,
                          fit_rows=len(indices), weight_sum=mass, effective_n=ess,
                          max_feedback_ns=int(f.release_ns.iloc[indices].max()),
                          strata=json.dumps({f'{s}/{p}': values for (s, p), values in support.items()}))
            if model is not None:
                update.update({f'fit_{k}': v for k, v in model.fit_receipt_.items() if isinstance(v, (int, float, str, bool))})
            updates.append(update)
            for at, i in enumerate(query):
                stratum = support[(f.scale.iloc[i], f.phase.iloc[i])]
                receipts.append(dict(variant=variant, snapshot_id=variant, snapshot_ns=cutoff,
                    origin_id=f.origin_id.iloc[i], t_ns=int(f.t_ns.iloc[i]), date=f.date.iloc[i],
                    adapted=bool(eligible[at]), fallback_reason=reasons[at], fit_rows=len(indices),
                    weight_sum=mass, effective_n=ess, max_feedback_ns=update['max_feedback_ns'],
                    stratum_weight=stratum['mass'], stratum_effective_n=stratum['ess']))
    protocol = dict(
        status='FINAL_POST_HOC_MASS_AND_SHUFFLE_CONTROLS', main_source=str(source),
        main_manifest_sha256=digest(source / 'manifest.json'), prior_controls_source=str(old),
        prior_controls_manifest_sha256=digest(old / 'manifest.json'), variants=list(NEW_VARIANTS),
        config=cfg, target_changed=False, fit_clock_ns=cutoff, last2_validation_dates=validation_dates[-2:],
        all_validation_rows=len(validation), last2_validation_rows=len(last2),
        selection='Fixed three controls after observed study_v1 and controls_v1 findings; same archive, no blind confirmation or hyperparameter search.',
        last2='First-issued known full-H matured validation episodes on final two validation dates; unit weights; fit once before first test day and freeze across all test contracts.',
        matched_mass='All validation first episodes, uniform weight n_last2/n_all. Matches total weight and ridge coefficient to last2; ESS and distinct histories remain larger. This separates regularization mass from history diversity, not every recency confound.',
        protected_shuffle='Project saved main shuffled adapter onto the frozen NONE/DEEP/EXTEND marginals, retaining its within-event shape.',
        query_guard='Same support thresholds as main: >=40 weighted mass/ESS overall, >=20 per stratum, query episode absent from fitted history.',
        evaluation='Test only, identical issued origins including fallbacks; static controls leave pretest forecasts unchanged.',
    )
    dump(output / 'protocol.json', protocol)
    np.savez_compressed(output / 'predictions.npz', **predictions)
    np.savez_compressed(output / 'coefficients.npz', **coefficients)
    np.savez_compressed(output / 'fit_history.npz', **histories)
    np.savez_compressed(output / 'fit_weights.npz', **weights)
    pd.DataFrame(updates).to_parquet(output / 'updates.parquet', index=False)
    pd.DataFrame(receipts).to_parquet(output / 'receipts.parquet', index=False)
    metrics, daily = [], []
    for name, p in {**reference, **predictions}.items():
        metrics.append({**summarize(p[test], f.loc[test], name, 'test'), 'horizon': 300})
        for day, part in f.loc[test].groupby('date'):
            daily.append({**summarize(p[part.index], part, name, 'test'), 'date': day, 'horizon': 300})
    pd.DataFrame(metrics).to_csv(output / 'metrics.csv', index=False)
    daily = pd.DataFrame(daily)
    daily.to_parquet(output / 'daily.parquet', index=False)
    pairs = [(name, 'frozen_path') for name in NEW_VARIANTS]
    pairs += [('cal_both', 'cal_validation_last2_frozen'), ('cal_both', 'cal_validation_matched_mass'),
              ('conditional_both_preserve_event', 'cal_both_preserve_event'),
              ('conditional_both_preserve_event', 'conditional_both_shuffled_preserve_event')]
    contrasts = []
    rng = np.random.default_rng(cfg['seed'] + 2)
    for variant, baseline in pairs:
        a = daily.loc[daily.variant.eq(variant)].set_index('date')
        b = daily.loc[daily.variant.eq(baseline)].set_index('date')
        for metric in ('structured_loss', 'transition_nll', 'depth_rps', 'extension_rps', 'conditional_transition_nll'):
            difference = (a[metric] - b[metric]).dropna().to_numpy()
            boot = difference[rng.integers(0, len(difference), (1999, len(difference)))].mean(1)
            contrasts.append(dict(variant=variant, baseline=baseline, metric=metric, days=len(difference),
                mean_difference=float(difference.mean()), interval_low=float(np.quantile(boot, .025)),
                interval_high=float(np.quantile(boot, .975)), improved_days=int((difference < 0).sum())))
    dump(output / 'contrasts.json', contrasts)
    event_error = float(np.max(np.abs(distribution_marginals(predictions[NEW_VARIANTS[2]])['event']
                                       - distribution_marginals(base)['event'])))
    for filename, expected in hashes.items():
        check(Path(filename), expected)
    diagnostics = dict(all_main_and_prior_control_hashes_unchanged=True,
        max_event_preservation_error=event_error,
        static_predictions_unchanged_before_test=all(np.array_equal(predictions[name][~test], base[~test]) for name in histories),
        all_feedback_strictly_before_fit=all(u['max_feedback_ns'] < cutoff for u in updates),
        fit_status={u['variant']: u['status'] for u in updates},
        elapsed_seconds=time.perf_counter() - started)
    dump(output / 'diagnostics.json', diagnostics)
    dump(output / 'manifest.json', dict(status='POST_HOC_SUPPLEMENTAL_CONTROLS_COMPLETE',
        main_manifest_sha256=digest(source / 'manifest.json'), prior_controls_manifest_sha256=digest(old / 'manifest.json'),
        implementation={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__),
            *[Path(__file__).with_name(n) for n in ('controls.py', 'run.py', 'memory.py', 'learner.py')],
            ROOT / 'experiments/relative_episode_v1/loss.py', ROOT / 'experiments/relative_episode_v1/study.py']},
        artifacts={p.name: digest(p) for p in output.iterdir() if p.is_file()}))
    print(json.dumps({'controls_output': str(output), 'elapsed_seconds': round(time.perf_counter() - started, 2)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='research_results/adaptive_learning_v1/study_v1')
    parser.add_argument('--out', default='research_results/adaptive_learning_v1/study_v1/controls_v2')
    args = parser.parse_args()
    run(ROOT / args.source, ROOT / args.out)


if __name__ == '__main__':
    main()
