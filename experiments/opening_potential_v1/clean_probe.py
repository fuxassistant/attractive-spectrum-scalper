"""One bounded posthoc clean-value gate diagnostic; no fitting or search.

The clean head, four actions, .05R threshold, and 331s decision clock are fixed.
Selection uses only saved predictions. Economic consequences are evaluated
after selection; they are never substituted for the clean selection score.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.mechanical_lab.data import ROOT
from .run import fixed_slots


SPEC = {
    'version': 'opening_clean_probe_v1', 'status': 'POSTHOC_DIAGNOSTIC',
    'selection': 'argmax saved predicted clean_reward_R among existing four actions; strictly >0.05R else WAIT',
    'threshold_R': .05, 'decision_spacing_seconds': 331,
    'population': 'existing validation and test dates, excluded_main=false, identical fixed331s slots',
    'variants': 'all existing variants with both saved q_clean and q_economic; report every variant without selecting a winner',
    'fit': 'none; no threshold, target, coefficient, memory or model changes',
    'matched_controls': ['always_LONG', 'always_SHORT', 'with_leg', 'against_leg', 'random_side', 'WAIT'],
    'control_contract': 'same chosen origin and take_multiple; side-only substitutions; deterministic sha256(origin_id) side control',
    'unknown': 'unresolved selected model economic action blocks remainder of date, as original replay; any unresolved selected action invalidates its whole economic total',
    'clean_unknown': 'any nonfinite selected clean consequence invalidates the whole clean total; no partial positive total',
    'weighting': 'mean R gives equal weight to normalized reward per trade; sum USD/oz gives fixed one-ounce exposure and weights R reward by its frozen risk_per_oz',
    'prediction_fields': {
        'selection_predicted_clean_R': 'maximum clean prediction used to gate this origin, shared by matched controls',
        'action_predicted_clean_R': 'saved clean prediction for the actual model/control action, WAIT=0',
        'predicted_economic_R': 'original saved economic prediction for the actual model/control action, WAIT=0',
    },
    'poison_check': 'candidate clean choice invariant to arbitrary outcome/status/path label changes; replay choice invariant to reward/path label changes while support/status clocks are preserved',
    'limitations_ru': [
        'Это дополнительная диагностика после основного опыта на уже исследованных датах, без свежего подтверждения.',
        'Чистая модель оценивает действия в общей bid-координате без комиссии, спреда и задержки.',
        'Экономические последствия получены отдельным BBO replay с ранее заданными задержкой и комиссией; это не простое вычитание комиссии из чистого пути.',
        'Положительное среднее R и положительный результат при фиксированной унции являются разными утверждениями.',
        'Ни вариант, ни порог, ни контроль не выбираются победителем по результатам этой диагностики.',
    ],
}


def _hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write(path, value):
    Path(path).write_text(json.dumps(_clean(value), ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def _population(frame):
    slots = set(fixed_slots(frame, SPEC['decision_spacing_seconds']))
    population = frame.loc[frame.origin_id.isin(slots) & frame.split.isin(['validation', 'test'])]
    groups = list(population.groupby('origin_id', sort=False))
    if any(len(g) != 4 for _, g in groups):
        raise ValueError('Exactly four actions required per physical origin')
    indices = np.vstack([g.index.to_numpy(int) for _, g in groups])
    first = frame.loc[indices[:, 0]].reset_index(drop=True)
    return indices, first


def candidate_choices(frame, pred):
    """No outcomes, execution status, or future paths are read in this function."""
    indices, first = _population(frame)
    variants = sorted(k[:-len('__q_clean')] for k in pred if k.endswith('__q_clean'))
    choices = {}
    for variant in variants:
        values = pred[variant+'__q_clean'][indices]
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite saved clean predictions')
        best = np.argmax(values, axis=1)
        scores = values[np.arange(len(values)), best]
        choices[variant] = {'row_index': indices[np.arange(len(indices)), best],
                            'score': scores, 'selected': scores > SPEC['threshold_R']}
    return indices, first, choices


def replay(frame, pred):
    indices, first, choices = candidate_choices(frame, pred)
    output = []
    physical = frame.physical_side.to_numpy(int)[indices]
    takes = frame.take_R.to_numpy(float)[indices]
    hashes = np.array([1 if int(hashlib.sha256(oid.encode()).hexdigest()[:8], 16) % 2 else -1
                       for oid in first.origin_id], dtype=int)
    source_columns = ['action_id', 'economic_status', 'economic_reward_R', 'economic_reward_usd_oz',
        'clean_reward_R', 'clean_reward_usd_oz', 'economic_entry_ns', 'economic_exit_ns']
    for variant, choice in choices.items():
        best = choice['row_index']; selected = choice['selected']
        good_status = frame.economic_status.iloc[best].isin(['COMPLETE', 'EMPTY']).to_numpy()
        keep = np.ones(len(first), bool)
        for _, positions in first.groupby('date', sort=False).indices.items():
            p = np.asarray(positions, int)
            bad = p[selected[p] & ~good_status[p]]
            if len(bad):
                keep[p[p > bad[0]]] = False
        chosen_take = frame.take_R.to_numpy(float)[best]
        controls = {'model': None, 'WAIT': None, 'always_LONG': np.ones(len(first), int),
            'always_SHORT': -np.ones(len(first), int), 'with_leg': first.side.to_numpy(int),
            'against_leg': -first.side.to_numpy(int), 'random_side': hashes}
        for control, side in controls.items():
            eligible = keep if control in ('model', 'WAIT') else keep & selected
            positions = np.flatnonzero(eligible)
            if not len(positions):
                continue
            if side is None:
                index = best[positions]
            else:
                matching = (physical[positions] == side[positions, None]) & (takes[positions] == chosen_take[positions, None])
                if not np.all(matching.sum(1) == 1):
                    raise ValueError('Ambiguous matched side/take action')
                index = indices[positions, np.argmax(matching, axis=1)]
            acting = selected[positions] if control == 'model' else np.zeros(len(positions), bool) if control == 'WAIT' else np.ones(len(positions), bool)
            part = first.iloc[positions][['origin_id', 'date', 'split', 't_ns', 'risk_per_oz']].reset_index(drop=True)
            part['variant'] = variant; part['control'] = control; part['selected'] = acting
            part['selection_predicted_clean_R'] = choice['score'][positions]
            part['action_predicted_clean_R'] = np.where(acting, pred[variant+'__q_clean'][index], 0.)
            part['predicted_economic_R'] = np.where(acting, pred[variant+'__q_economic'][index], 0.)
            for column in source_columns:
                values = frame[column].to_numpy()[index]
                default = 'WAIT' if column in ('action_id', 'economic_status') else -1 if column.endswith('_ns') else 0.
                part[column] = np.where(acting, values, default)
            output.append(part)
    return pd.concat(output, ignore_index=True)


def weighting_description(trades):
    valid = np.isfinite(trades.clean_reward_R) & np.isfinite(trades.clean_reward_usd_oz)
    if not valid.all():
        return {'trades': len(trades), 'complete': False, 'unknown': int((~valid).sum())}
    r = trades.clean_reward_R.to_numpy(float)
    width = trades.risk_per_oz.to_numpy(float)
    dollars = trades.clean_reward_usd_oz.to_numpy(float)
    if not len(r):
        return {'trades': 0, 'complete': True, 'clean_total_R': 0., 'clean_total_usd_oz': 0.}
    covariance = np.mean((r-r.mean())*(width-width.mean()))
    error = np.max(np.abs(dollars-r*width))
    if error > 1e-10:
        raise AssertionError('R to USD/oz scaling does not reproduce actual consequence')
    return {'trades': len(trades), 'complete': True, 'clean_mean_R': r.mean(), 'clean_total_R': r.sum(),
        'clean_mean_usd_oz': dollars.mean(), 'clean_total_usd_oz': dollars.sum(),
        'mean_risk_usd_oz': width.mean(), 'risk_min_usd_oz': width.min(), 'risk_max_usd_oz': width.max(),
        'mean_R_times_mean_risk': r.mean()*width.mean(), 'covariance_R_risk': covariance,
        'decomposed_mean_usd_oz': r.mean()*width.mean()+covariance,
        'max_row_scaling_error': error,
        'explanation_ru': 'Каждая сделка получает одинаковый вес в среднем R. При фиксированной унции результат каждой сделки равен R-результату, умноженному на её собственную ширину риска в USD/oz. Поэтому знак суммы при фиксированной унции может отличаться от знака среднего R.'}


def metrics(trace):
    output = []
    for (variant, control, split), g in trace.groupby(['variant', 'control', 'split']):
        trades = g.loc[g.selected]
        economic_good = trades.economic_status.isin(['COMPLETE', 'EMPTY']) & np.isfinite(trades.economic_reward_R) & np.isfinite(trades.economic_reward_usd_oz)
        clean_good = np.isfinite(trades.clean_reward_R) & np.isfinite(trades.clean_reward_usd_oz)
        economic_complete = bool(economic_good.all()); clean_complete = bool(clean_good.all())
        item = {'variant': variant, 'control': control, 'split': split, 'decision_rows': len(g),
            'selected': len(trades), 'wait': int((~g.selected).sum()), 'wait_rate': float((~g.selected).mean()),
            'days': int(g.date.nunique()), 'selected_days': int(trades.date.nunique()),
            'filled': int(trades.economic_status.eq('COMPLETE').sum()),
            'economic_complete': economic_complete, 'clean_complete': clean_complete,
            'economic_unresolved': int((~economic_good).sum()), 'clean_unresolved': int((~clean_good).sum()),
            'selected_actions': trades.action_id.value_counts().to_dict(),
            'selection_predicted_clean_mean_R': trades.selection_predicted_clean_R.mean() if len(trades) else None,
            'action_predicted_clean_mean_R': trades.action_predicted_clean_R.mean() if len(trades) else None,
            'predicted_economic_mean_R': trades.predicted_economic_R.mean() if len(trades) else None,
            'weighting': weighting_description(trades),
        }
        for kind, complete in [('economic', economic_complete), ('clean', clean_complete)]:
            for unit in ('R', 'usd_oz'):
                values = trades[kind+'_reward_'+unit]
                item[kind+'_total_'+unit] = values.sum() if complete else None
                item[kind+'_mean_'+unit] = values.mean() if complete and len(values) else None
            if complete:
                daily = trades.groupby('date')[kind+'_reward_usd_oz'].sum()
                path = np.r_[0., trades[kind+'_reward_usd_oz'].cumsum().to_numpy()]
                item[kind+'_positive_dates'] = int((daily>0).sum())
                item[kind+'_max_realized_drawdown_usd_oz'] = float((np.maximum.accumulate(path)-path).max())
            else:
                item[kind+'_positive_dates'] = None
                item[kind+'_max_realized_drawdown_usd_oz'] = None
        output.append(item)
    return output


def verify_selection(frame, pred, trace):
    indices, first, original = candidate_choices(frame, pred)
    poison = frame.copy()
    for column in poison:
        if '_reward_' in column:
            poison[column] = np.where(np.arange(len(poison)) % 2, 1e9, -1e9)
        elif column in ('clean_state_index', 'retention_state_index', 'clean_event'):
            poison[column] = 999 if column.endswith('index') else 'POISON'
    _, _, poisoned = candidate_choices(poison, pred)
    comparisons = 0
    for variant in original:
        for field in original[variant]:
            np.testing.assert_array_equal(original[variant][field], poisoned[variant][field])
            comparisons += len(original[variant][field])
    poisoned_trace = replay(poison, pred)
    decision_columns = ['variant', 'control', 'origin_id', 'date', 'split', 't_ns',
        'action_id', 'selected', 'selection_predicted_clean_R', 'action_predicted_clean_R', 'predicted_economic_R']
    pd.testing.assert_frame_equal(trace[decision_columns], poisoned_trace[decision_columns], check_exact=True)
    # Availability status controls blocking, not the proposed clean choice.
    poison.economic_status = 'POISON'
    poison.full_horizon_known = ~poison.full_horizon_known
    _, _, status_poisoned = candidate_choices(poison, pred)
    for variant in original:
        for field in original[variant]:
            np.testing.assert_array_equal(original[variant][field], status_poisoned[variant][field])
    # Reconstruct independent origin-wise argmax with pandas instead of the vectorized gather.
    lookup = {(oid, action): int(i) for i, oid, action in zip(frame.index, frame.origin_id, frame.action_id)}
    groups = {oid: indices[i] for i, oid in enumerate(first.origin_id)}
    checked = 0
    for r in trace.loc[trace.control.eq('model')].itertuples():
        group = frame.loc[groups[r.origin_id]]
        score = pd.Series(pred[r.variant+'__q_clean'][group.index], index=group.index)
        best = int(score.idxmax()); active = bool(score.max() > .05)
        assert r.selected == active
        assert r.selection_predicted_clean_R == score.max()
        assert r.action_id == (frame.action_id.iloc[best] if active else 'WAIT')
        assert r.predicted_economic_R == (pred[r.variant+'__q_economic'][best] if active else 0.)
        checked += 1
    # All actual actions, including matched controls, retain original head meanings.
    for r in trace.loc[trace.selected].itertuples():
        index = lookup[(r.origin_id, r.action_id)]
        assert r.action_predicted_clean_R == pred[r.variant+'__q_clean'][index]
        assert r.predicted_economic_R == pred[r.variant+'__q_economic'][index]
    return {'candidate_prediction_fields_checked': comparisons, 'model_decisions_checked': checked,
        'outcome_poison': 'EXACT_CANDIDATE_CHOICE_INVARIANCE',
        'replay_reward_and_path_poison': 'EXACT_DECISION_TRACE_INVARIANCE with original support/status clocks',
        'availability_status_poison': 'EXACT_CANDIDATE_CHOICE_INVARIANCE; actual replay blocking intentionally depends on status',
        'prediction_field_semantics': 'original clean and economic heads verified separately for every selected model/control action'}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--study', required=True)
    args = parser.parse_args(); study = Path(args.study)
    if not study.is_absolute(): study = ROOT/study
    if not study.is_dir(): raise ValueError('Study directory does not exist')
    spec_path = study/'clean_probe_spec.json'
    if spec_path.exists():
        if json.loads(spec_path.read_text(encoding='utf-8'))['spec'] != SPEC:
            raise ValueError('Existing clean probe specification differs')
    else:
        _write(spec_path, {'written_before_calculation_utc': datetime.now(timezone.utc).isoformat(),
                          'implementation_sha256': _hash(__file__), 'spec': SPEC})
    source_names = ['observations.parquet', 'predictions.npz', 'protocol.json', 'policy_trace.parquet']
    sources = {name: _hash(study/name) for name in source_names}
    protocol = json.loads((study/'protocol.json').read_text(encoding='utf-8'))
    if protocol['config']['policy']['decision_spacing_seconds'] != 331:
        raise ValueError('Primary decision clock differs')
    frame = pd.read_parquet(study/'observations.parquet')
    with np.load(study/'predictions.npz') as source:
        pred = {k: source[k] for k in source.files if k.endswith(('__q_clean', '__q_economic'))}
    if any(len(v) != len(frame) for v in pred.values()): raise ValueError('Prediction row count mismatch')
    trace = replay(frame, pred)
    checks = verify_selection(frame, pred, trace)
    primary = pd.read_parquet(study/'policy_trace.parquet')
    primary = primary.loc[primary.variant.eq('sequence') & primary.control.eq('model') & primary.split.eq('test') & primary.selected]
    result = {'status': 'POSTHOC_DIAGNOSTIC_COMPLETE', 'spec': SPEC, 'spec_sha256': _hash(spec_path),
        'sources_sha256': sources, 'implementation_sha256': _hash(__file__), 'checks': checks,
        'metrics': metrics(trace), 'primary_economic_gate_sequence_test_weighting': weighting_description(primary),
        'interpretation_ru': 'Все прежние варианты получают одну дополнительную проверку: выбор по чистому прогнозу без нового обучения. Экономический прогноз и последствия записаны отдельно. Результаты не используются для выбора победителя или нового порога.'}
    trace.to_parquet(study/'clean_probe_trace.parquet', index=False)
    result['trace_sha256'] = _hash(study/'clean_probe_trace.parquet')
    for name, sha in sources.items():
        if _hash(study/name) != sha: raise AssertionError('Original study source changed during diagnostic')
    _write(study/'clean_probe.json', result)
    print(json.dumps({'status': result['status'], 'trace_rows': len(trace),
        'sequence_test': [r for r in result['metrics'] if r['variant']=='sequence' and r['control']=='model' and r['split']=='test'],
        'primary_gate_weighting': result['primary_economic_gate_sequence_test_weighting']}, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
