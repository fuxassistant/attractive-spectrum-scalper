"""Compare what previous and current observed sessions can teach causally."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from experiments.mechanical_lab.data import ROOT, digest
from experiments.loser_walkforward_v2.prepare import check, dump
from experiments.relative_episode_v1.loss import distribution_marginals
from experiments.relative_episode_v1.study import row_scores, summarize
from .learner import SemanticTilt, BASIS_NAMES
from .memory import SessionHistory

NS = 1_000_000_000
STRATA = [('local', 'DRIVE'), ('local', 'COUNTER'), ('broad', 'DRIVE'), ('broad', 'COUNTER')]
VARIANTS = {
    **{f'cal_{w}': ('cal', w) for w in ('previous', 'current', 'both')},
    **{f'conditional_{w}': ('conditional', w) for w in ('previous', 'current', 'both')},
    **{f'mix_{w}': ('mix', w) for w in ('previous', 'current', 'both')},
    'conditional_handover': ('conditional', 'handover'),
    'conditional_both_shuffled': ('shuffled', 'both'),
}


class BoundedFeatures:
    """Four phase/scale intercepts plus bounded residual-context features."""
    def fit(self, frame, columns):
        self.columns = list(columns)
        x = frame[self.columns].to_numpy(float)
        self.median = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in x.T])
        v = np.where(np.isfinite(x), x, self.median)
        self.std = v.std(0)
        self.std[self.std < 1e-8] = 1.
        return self

    def transform(self, frame):
        x = frame[self.columns].to_numpy(float)
        missing = ~np.isfinite(x)
        z = np.tanh((np.where(missing, self.median, x) - self.median) / (2 * self.std))
        strata = np.column_stack([(frame.scale.eq(s) & frame.phase.eq(p)).to_numpy(float) for s, p in STRATA])
        if not np.all(strata.sum(1) == 1):
            raise ValueError('Unknown scale or phase')
        return np.c_[strata, z, missing.astype(float)]

    def receipt(self):
        return dict(columns=self.columns, median=self.median, std=self.std,
                    formula='tanh((finite_x - training_median)/(2*training_std)); missing=>0 plus indicator',
                    strata=STRATA, fit_source='original training split only')


def mixture_weights(scores, weights, prior_mass=80.):
    """Conservative expert preference, not a Bayesian posterior or hard switch."""
    scores, weights = np.asarray(scores, float), np.asarray(weights, float)
    if scores.ndim != 2 or len(scores) != len(weights) or scores.shape[1] < 2:
        raise ValueError('scores must match one weight per history row and >=2 experts')
    if not np.isfinite(scores).all() or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('Finite scores and nonnegative positive-mass weights required')
    if not np.isfinite(prior_mass) or prior_mass <= 0:
        raise ValueError('positive prior_mass required')
    n_eff = weights.sum() ** 2 / (weights @ weights)
    means = np.average(scores, axis=0, weights=weights)
    rho = min(.75, n_eff / (n_eff + prior_mass))
    logits = -.1 * min(n_eff, prior_mass) * (means - means.mean())
    return (1 - rho) / scores.shape[1] + rho * softmax(logits)


def shuffled_context(x, frame, seed):
    """Shuffle only mature residual X, keeping y/prior and phase/scale intact."""
    result = x.copy()
    rng = np.random.default_rng(seed)
    groups = frame.reset_index(drop=True).groupby(['ordinary_session_date', 'scale', 'phase'], sort=True).indices
    for ix in groups.values():
        result[ix, 4:] = x[rng.permutation(ix), 4:]
    return result


def snapshots(frame, hours):
    base = frame.split.ne('train') & ~frame.excluded_main
    t = frame.t_ns.to_numpy(np.int64)
    for day, part in frame.loc[base].groupby('ordinary_session_date', sort=True):
        midnight = int(pd.Timestamp(day, tz='UTC').value)
        for i, hour in enumerate(hours):
            start = midnight + hour * 3600 * NS
            end = midnight + (hours[i + 1] if i + 1 < len(hours) else 24) * 3600 * NS
            ix = part.index[(t[part.index] >= start) & (t[part.index] < end)].to_numpy(int)
            if len(ix):
                yield str(day), int(start), ix


def run(source, output, cfg):
    if cfg['handover_current_episodes'] != 128:
        raise ValueError('SessionHistory handover contract uses exactly 128 current episodes')
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    for name in ('observations.parquet', 'predictions.npz'):
        check(source / name, manifest['artifacts'][name])
    original = pd.read_parquet(source / 'observations.parquet')
    take = original.horizon.eq(cfg['horizon']).to_numpy()
    f = original.loc[take].reset_index(drop=True)
    if not f.origin_id.is_unique or cfg['horizon'] != 300:
        raise ValueError('This probe uses exactly one H300 row per origin')
    with np.load(source / 'predictions.npz') as z:
        expert_p = np.stack([z[name][take] for name in cfg['experts']], axis=1)
        base = z[cfg['base']][take].copy()
    pool = expert_p.mean(1)
    predictions = {'frozen_path': base.copy(), 'frozen_pool': pool.copy()}
    for name, (kind, _) in VARIANTS.items():
        predictions[name] = (pool if kind == 'mix' else base).copy()
    training = f.split.eq('train') & f.known & ~f.excluded_main
    transform = BoundedFeatures().fit(f.loc[training], cfg['conditional_features'])
    X = transform.transform(f)
    memory = SessionHistory(f)
    y = f.state_index.to_numpy(int)
    scores = np.zeros((len(f), len(cfg['experts'])))
    known = f.known.to_numpy(bool)
    for j in range(len(cfg['experts'])):
        scores[known, j] = row_scores(expert_p[known, j], y[known])['structured_loss']
    protocol = {
        'config': cfg, 'source': str(source), 'source_manifest_sha256': digest(source / 'manifest.json'),
        'source_commit': '371cc6b', 'variants': list(predictions), 'training_rows': int(training.sum()),
        'rows': len(f), 'horizon': 300, 'target_changed': False,
        'actual_days': f.loc[~f.excluded_main].groupby('split').ordinary_session_date.nunique().to_dict(),
        'primary_score': 'original structured proper data score',
        'phase_scale_calibration': '4 phase/scale intercepts ×12 semantic state basis directions',
        'conditional_learning': 'same 4 intercepts plus 6 bounded context values and 6 missing indicators',
        'feature_transform': transform.receipt(), 'semantic_basis': BASIS_NAMES,
        'market_day': 'ordinary_session_date; observed 07:00–20:30 UTC slice, not full venue session',
        'previous': 'previous observed contiguous ordinary weekday session, same contract; missing weekday/exclusion breaks transfer',
        'current': 'only first-issued episode snapshots with full-H release strictly before fixed model snapshot',
        'history': 'only out-of-training issued forecasts; validation history may feed subsequent test',
        'query_guard': 'if query episode was in fitted history, use frozen baseline; query stratum needs weighted mass>=20 and ESS>=20',
        'handover': 'previous weight=max(0,1-number_current_mature_episodes/128), current weight=1',
        'expert_weights': 'rho=min(.75,ESS/(ESS+80)); (1-rho)/3 + rho*softmax(-.1*min(ESS,80)*(mean_score-mean_across_experts))',
        'shuffled_control': 'permute mature residual feature rows jointly within market_day/scale/phase; labels and frozen priors remain paired',
        'comparison': 'all issued forecasts, fixed row weight1, fallback included; paired-day descriptive intervals',
    }
    dump(output / 'protocol.json', protocol)
    updates, receipts, parameters = [], [], {}
    with threadpool_limits(limits=1):
        for snapshot_number, (day, clock, query) in enumerate(snapshots(f, cfg['update_hours_utc'])):
            for name, (kind, window) in VARIANTS.items():
                h = memory.history(clock, day, window)
                js, weights = h['indices'], h['weights']
                nstratum = {(s, p): int((f.scale.iloc[js].eq(s) & f.phase.iloc[js].eq(p)).sum()) for s, p in STRATA}
                stratum_mass, stratum_ess = {}, {}
                for s, phase in STRATA:
                    w = weights[(f.scale.iloc[js].eq(s) & f.phase.iloc[js].eq(phase)).to_numpy()]
                    stratum_mass[(s, phase)] = float(w.sum())
                    stratum_ess[(s, phase)] = float(w.sum() ** 2 / (w @ w)) if len(w) else 0.
                status = 'INSUFFICIENT_SUPPORT'
                model = None
                mix = np.full(len(cfg['experts']), 1 / len(cfg['experts']))
                fit = {}
                key = f'{name}_{snapshot_number:04d}'
                if h['weight_sum'] >= cfg['minimum_weight'] and h['effective_n'] >= cfg['minimum_effective_n']:
                    if kind == 'mix':
                        mix = mixture_weights(scores[js], weights, cfg['prior_mass'])
                        status = 'FITTED'
                    else:
                        xhist = X[js, :4] if kind == 'cal' else X[js]
                        if kind == 'shuffled':
                            salt = int.from_bytes(hashlib.sha256(f'{cfg["seed"]}:{day}:{clock}'.encode()).digest()[:8], 'little')
                            xhist = shuffled_context(xhist, f.iloc[js], salt)
                        model = SemanticTilt().fit(base[js], xhist, y[js], weights,
                            prior_mass=cfg['prior_mass'], max_iter=cfg['max_iter'])
                        fit = model.fit_receipt_
                        parameters[key] = model.theta_.copy()
                        status = 'FITTED' if fit['converged'] else 'OPTIMIZER_REJECTED'
                entry = {k: v for k, v in h.items() if k not in ('indices', 'weights')}
                entry.update(variant=name, snapshot_ns=clock, market_day=day, snapshot_id=key,
                             status=status, fit_rows=len(js), theta_norm=float(np.linalg.norm(model.theta_)) if model else 0.,
                             feature_count=4 if kind == 'cal' else X.shape[1] if kind != 'mix' else 0,
                             stratum_counts=json.dumps({f'{s}/{p}': n for (s, p), n in nstratum.items()}),
                             stratum_weight=json.dumps({f'{s}/{p}': n for (s, p), n in stratum_mass.items()}),
                             stratum_ess=json.dumps({f'{s}/{p}': n for (s, p), n in stratum_ess.items()}),
                             **{f'w_{expert}': float(w) for expert, w in zip(cfg['experts'], mix)})
                entry.update({f'fit_{k}': v for k, v in fit.items() if isinstance(v, (int, float, str, bool))})
                updates.append(entry)
                train_episodes = set(f.episode_id.iloc[js])
                eligible = np.array([status == 'FITTED' and f.episode_id.iloc[i] not in train_episodes
                    and stratum_mass[(f.scale.iloc[i], f.phase.iloc[i])] >= cfg['minimum_query_stratum_episodes']
                    and stratum_ess[(f.scale.iloc[i], f.phase.iloc[i])] >= cfg['minimum_query_stratum_episodes'] for i in query])
                admitted = query[eligible]
                if len(admitted):
                    if kind == 'mix':
                        predictions[name][admitted] = np.einsum('nek,e->nk', expert_p[admitted], mix)
                    else:
                        xquery = X[admitted, :4] if kind == 'cal' else X[admitted]
                        predictions[name][admitted] = model.predict_proba(base[admitted], xquery)
                p = predictions[name][query]
                baseline = pool[query] if kind == 'mix' else base[query]
                event = distribution_marginals(p)['event']
                base_event = distribution_marginals(baseline)['event']
                for at, i in enumerate(query):
                    reason = '' if eligible[at] else status if status != 'FITTED' else (
                        'QUERY_EPISODE_IN_HISTORY' if f.episode_id.iloc[i] in train_episodes else 'STRATUM_SUPPORT')
                    receipts.append(dict(variant=name, origin_id=f.origin_id.iloc[i], date=f.date.iloc[i],
                        market_day=day, t_ns=int(f.t_ns.iloc[i]), snapshot_ns=clock, snapshot_id=key,
                        adapted=bool(eligible[at]), fallback_reason=reason, n_previous=h['n_previous'],
                        n_current=h['n_current'], weight_sum=h['weight_sum'], effective_n=h['effective_n'],
                        previous_day=h['previous_day'], reset_reason=h['reset_reason'],
                        max_feedback_ns=h['max_feedback_ns'], stratum_episodes=nstratum[(f.scale.iloc[i], f.phase.iloc[i])],
                        stratum_weight=stratum_mass[(f.scale.iloc[i], f.phase.iloc[i])],
                        stratum_effective_n=stratum_ess[(f.scale.iloc[i], f.phase.iloc[i])],
                        l1_change=float(np.abs(p[at] - baseline[at]).sum()),
                        base_none=float(base_event[at, 0]), base_deep=float(base_event[at, 1]), base_extend=float(base_event[at, 2]),
                        new_none=float(event[at, 0]), new_deep=float(event[at, 1]), new_extend=float(event[at, 2])))
            if snapshot_number % 7 == 6:
                print(json.dumps({'day': day, 'snapshots': snapshot_number + 1,
                                  'elapsed_seconds': round(time.perf_counter() - started, 2)}), flush=True)
    f.to_parquet(output / 'observations.parquet', index=False)
    pd.DataFrame(updates).to_parquet(output / 'updates.parquet', index=False)
    pd.DataFrame(receipts).to_parquet(output / 'receipts.parquet', index=False)
    np.savez_compressed(output / 'predictions.npz', **predictions)
    np.savez_compressed(output / 'coefficients.npz', **parameters)
    dump(output / 'features.json', transform.receipt())
    metrics, daily, conditional = [], [], []
    for name, p in predictions.items():
        for split in ('validation', 'test'):
            keep = f.split.eq(split) & ~f.excluded_main
            metrics.append({**summarize(p[keep], f.loc[keep], name, split), 'horizon': 300})
            for day, g in f.loc[keep].groupby('date'):
                daily.append({**summarize(p[g.index], g, name, split), 'date': day, 'horizon': 300})
            for columns in (['scale', 'phase'], ['clock_bucket'], ['symbol']):
                for value, g in f.loc[keep].groupby(columns):
                    conditional.append({**summarize(p[g.index], g, name, split), 'horizon': 300,
                                        'group_fields': ','.join(columns), 'group': str(value)})
    daily = pd.DataFrame(daily)
    pd.DataFrame(metrics).to_csv(output / 'metrics.csv', index=False)
    daily.to_parquet(output / 'daily.parquet', index=False)
    pd.DataFrame(conditional).to_csv(output / 'conditional_metrics.csv', index=False)
    pairs = [(v, 'frozen_pool' if v.startswith('mix_') else 'frozen_path') for v in VARIANTS]
    pairs += [(f'conditional_{w}', f'cal_{w}') for w in ('previous', 'current', 'both')]
    pairs += [('conditional_both', 'conditional_both_shuffled'), ('conditional_handover', 'conditional_both'),
              ('conditional_both', 'conditional_previous'), ('conditional_both', 'conditional_current')]
    contrasts = []
    rng = np.random.default_rng(cfg['seed'])
    for variant, control in pairs:
        a = daily.loc[daily.variant.eq(variant) & daily.split.eq('test')].set_index('date')
        b = daily.loc[daily.variant.eq(control) & daily.split.eq('test')].set_index('date')
        for metric in ('structured_loss', 'transition_nll', 'depth_rps', 'extension_rps', 'conditional_transition_nll'):
            diff = (a[metric] - b[metric]).dropna().to_numpy()
            boot = diff[rng.integers(0, len(diff), (1999, len(diff)))].mean(1)
            contrasts.append(dict(variant=variant, baseline=control, metric=metric, days=len(diff),
                mean_difference=float(diff.mean()), interval_low=float(np.quantile(boot, .025)),
                interval_high=float(np.quantile(boot, .975)), improved_days=int((diff < 0).sum())))
    dump(output / 'contrasts.json', contrasts)
    r = pd.DataFrame(receipts)
    diagnostics = {'fit_status_counts': pd.DataFrame(updates).groupby(['variant', 'status']).size().to_dict(),
                   'fallback_counts': r.groupby(['variant', 'fallback_reason']).size().to_dict(),
                   'all_feedback_strictly_before_snapshot': bool((r.max_feedback_ns < r.snapshot_ns).all()),
                   'elapsed_seconds': time.perf_counter() - started,
                   'scope': 'No new blind dates; intervals exploratory; fixed 2-hour update delay; no trading policy'}
    diagnostics['fit_status_counts'] = {str(k): int(v) for k, v in diagnostics['fit_status_counts'].items()}
    diagnostics['fallback_counts'] = {str(k): int(v) for k, v in diagnostics['fallback_counts'].items()}
    dump(output / 'diagnostics.json', diagnostics)
    dump(output / 'manifest.json', dict(status='EXPLORATORY_ADAPTIVE_LEARNING_COMPLETE',
        source_manifest_sha256=digest(source / 'manifest.json'),
        implementation={str(p.relative_to(ROOT)): digest(p) for p in [
            *[Path(__file__).with_name(n) for n in ('run.py', 'memory.py', 'learner.py', 'config.json')],
            ROOT/'experiments/relative_episode_v1/loss.py', ROOT/'experiments/relative_episode_v1/study.py']},
        artifacts={p.name: digest(p) for p in output.iterdir() if p.is_file()}))
    print(json.dumps({'output': str(output), 'variants': len(predictions), 'rows': len(f),
                      'elapsed_seconds': time.perf_counter() - started}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='research_results/relative_episode_v1/study_v4')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8'))
    run(ROOT / args.source, ROOT / args.out, cfg)


if __name__ == '__main__':
    main()
