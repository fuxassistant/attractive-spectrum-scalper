"""Prespecified X-only descriptions of the already fitted opening machine.

Run after a study is complete: ``python -m experiments.opening_potential_v1.semantic_audit
--study research_results/opening_potential_v1/study_v1``. The specification is
written before loading observations or predictions. No model, policy, source
observation or original result is changed. Categories describe past visits to
the frozen price address; they do not certify a support/resistance level, a new
approach, a causal mechanism, or a profitable conditional strategy.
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
from .model import EVENT, TIME, row_scores


CATEGORIES = ('insufficient', 'mainly_passage', 'mainly_rejection', 'mixed')
PHASES = ('DRIVE', 'COUNTER')
ACTIONS = ('continuation_1r', 'continuation_2r', 'counter_1r', 'counter_2r')
TITLES = {
    'insufficient': 'Мало завершённых подходов',
    'mainly_passage': 'В прошлых подходах чаще проходили область',
    'mainly_rejection': 'В прошлых подходах чаще выходили обратно',
    'mixed': 'Смешанная история проходов и выходов обратно',
}
NARRATIVES = {
    'insufficient': 'В доступном окне завершено меньше трёх подходов с известной стороной входа. По этому критерию история места пока недостаточна для типизации.',
    'mainly_passage': 'Не менее двух третей завершённых подходов закончились выходом через противоположную сторону. Это описание прошлых взаимодействий с данной полосой, без обещания следующего прохода.',
    'mainly_rejection': 'Не менее двух третей завершённых подходов закончились выходом обратно со стороны входа. Это описание прошлых взаимодействий, без присвоения месту постоянного статуса поддержки или сопротивления.',
    'mixed': 'Завершено хотя бы три подхода, но ни проходы, ни выходы обратно не достигают доли двух третей. Простое название одного преобладающего исхода здесь недостаточно.',
}
SPEC = {
    'version': 'opening_semantic_audit_v1',
    'kind': 'FOLLOW_ON_DESCRIPTIVE_X_ONLY_AUDIT',
    'primary_variant': 'sequence', 'reference_variant': 'geometry',
    'population': 'split=test and excluded_main=false; all four frozen actions on identical origins',
    'expected_test_dates': 25,
    'memory_window': 'current plus up to four previous consecutive admitted weekdays, same contract',
    'address': 'fixed 1 USD/oz absolute bin containing frozen known extreme',
    'macro_completion': 'observed departure at least 1 USD/oz beyond bin edge; incomplete/support-censored episodes excluded from completed count',
    'categories': {
        'insufficient': 'completed < 3',
        'mainly_passage': 'completed >= 3 and 3 * total_pass >= 2 * completed',
        'mainly_rejection': 'completed >= 3 and 3 * total_reject >= 2 * completed',
        'mixed': 'completed >= 3 and neither two-thirds criterion holds',
    },
    'category_order': list(CATEGORIES), 'cross_with': list(PHASES),
    'category_input_columns': ['x_place_order_week_completed', 'x_place_order_week_pass_with',
        'x_place_order_week_pass_against', 'x_place_order_week_reject_with',
        'x_place_order_week_reject_against', 'phase'],
    'threshold_selection': 'fixed before audit reads outcomes; no best-cell or PnL-based category selection',
    'small_support_warning': {'origins_below': 100, 'dates_below': 10},
    'primary_decision': 'argmax sequence q_economic among four actions; strict q > 0.05R else WAIT; ties use stored action order',
    'minimum_predicted_economic_R': .05,
    'candidate_decisions': 'every test origin; descriptive and overlapping, not a realizable portfolio replay',
    'actual_decisions': 'existing sequence/model policy_trace, fixed 331s schedule; unresolved selected position blocks remainder of date',
    'q_calibration_edges_R': [None, -.5, -.1, 0., .05, .25, .5, 1., None],
    'q_calibration_bins': 'fixed left-closed/right-open predicted-value intervals; outer None means infinity',
    'means': 'row-weighted; day intervals separately use equal-weight supported date means',
    'day_interval': {'method': 'descriptive percentile bootstrap of observed date means', 'draws': 2000, 'seed': 92731, 'level': .95},
    'clean_eligibility': 'full_horizon_known and finite clean_reward_R, matching original path/mean evaluation',
    'economic_eligibility': 'economic_status COMPLETE or EMPTY and finite economic_reward_R; EMPTY is a known no-fill consequence',
    'retention_states': ['no_gain1', 'gain1_no_return_not_retained', 'gain1_no_return_retained',
        'gain1_return_not_retained', 'gain1_return_retained'],
    'retention_meaning': 'full-300s shadow path, including after action exit; gain1 is reaching +1R, return means later <=0, retained means terminal >=+0.5R conditional on prior gain1',
    'limits': [
        'Previously researched dates; this is not a fresh holdout.',
        'Different cell outcomes can reflect geometry, activity, phase, day composition or sampling; no causal interpretation.',
        'History category is not proof that current price is approaching or touching the query area.',
        'Four action outcomes share one future path; overlapping origins are not independent trades.',
        'No category, model, threshold or trading policy is selected using this audit.',
        'Economic replay is a specified BBO/latency/fee scenario, without queue, depth consumption or market impact.',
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
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _write(path, value):
    Path(path).write_text(json.dumps(_clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def categorize(frame):
    """Only declared causal X columns and phase are read here."""
    n = frame.x_place_order_week_completed.to_numpy(float)
    passes = (frame.x_place_order_week_pass_with + frame.x_place_order_week_pass_against).to_numpy(float)
    rejects = (frame.x_place_order_week_reject_with + frame.x_place_order_week_reject_against).to_numpy(float)
    if not np.isfinite(np.c_[n, passes, rejects]).all() or np.any(n < 0):
        raise ValueError('Invalid completed-approach counts')
    if not np.array_equal(n, passes + rejects):
        raise ValueError('Pass/rejection counts must partition completed approaches')
    if not frame.phase.isin(PHASES).all():
        raise ValueError('Unknown causal phase')
    result = np.full(len(frame), 'mixed', dtype=object)
    result[n < 3] = 'insufficient'
    result[(n >= 3) & (3 * passes >= 2 * n)] = 'mainly_passage'
    result[(n >= 3) & (3 * rejects >= 2 * n)] = 'mainly_rejection'
    return result


def _interval(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {'days': 0, 'mean': None, 'ci_low': None, 'ci_high': None}
    rng = np.random.default_rng(SPEC['day_interval']['seed'])
    draw = a[rng.integers(0, len(a), (SPEC['day_interval']['draws'], len(a)))].mean(1)
    return {'days': len(a), 'mean': a.mean(), 'ci_low': np.quantile(draw, .025),
            'ci_high': np.quantile(draw, .975), 'few_dates': len(a) < 10}


def _mean(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else None


def _q_metrics(g, pred, kind, bins=True):
    target = kind + '_reward_R'
    good = (g.full_horizon_known if kind == 'clean' else g.economic_status.isin(['COMPLETE', 'EMPTY']))
    good &= np.isfinite(g[target])
    valid = g.loc[good]
    ix = valid.index.to_numpy(int)
    y = valid[target].to_numpy(float)
    q = pred['sequence__q_' + kind][ix]
    error = q - y
    daily = pd.DataFrame({'date': valid.date.to_numpy(), 'observed': y, 'predicted': q,
        'bias': error}).groupby('date').mean()
    out = {'rows': len(g), 'known_rows': len(valid), 'excluded_unknown_rows': len(g)-len(valid),
        'supported_dates': int(valid.date.nunique()), 'observed_mean_R': _mean(y),
        'predicted_mean_R': _mean(q), 'calibration_bias_R': _mean(error),
        'mean_squared_error': _mean(error**2), 'observed_std_R': float(y.std()) if len(y) else None,
        'daily_observed_mean': _interval(daily.observed), 'daily_calibration_bias': _interval(daily.bias)}
    if kind == 'economic':
        out['complete_fills'] = int(valid.economic_status.eq('COMPLETE').sum())
        out['empty_no_fills'] = int(valid.economic_status.eq('EMPTY').sum())
    if bins:
        edges = np.array([-np.inf, -.5, -.1, 0., .05, .25, .5, 1., np.inf])
        out['calibration_bins'] = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            inside = (q >= lo) & (q < hi)
            out['calibration_bins'].append({'low_R': lo, 'high_R': hi, 'rows': int(inside.sum()),
                'dates': int(valid.iloc[np.flatnonzero(inside)].date.nunique()),
                'observed_mean_R': _mean(y[inside]), 'predicted_mean_R': _mean(q[inside]),
                'bias_R': _mean(error[inside]), 'mean_squared_error': _mean(error[inside]**2)})
    return out


def _path_metrics(g, pred):
    valid = g.loc[g.full_horizon_known]
    ix = valid.index.to_numpy(int)
    y = valid.clean_state_index.to_numpy(int)
    p = pred['sequence__path'][ix]
    ry = valid.retention_state_index.to_numpy(int)
    rp = pred['sequence__retention'][ix]
    if not len(valid):
        return {'known_rows': 0, 'excluded_unknown_rows': len(g), 'first_event': {}, 'retention': {}}
    observed_event = EVENT[y]
    event_p = np.column_stack([p[:, EVENT == e].sum(1) for e in range(3)])
    first = {name: {'observed_rate': _mean(observed_event == e), 'predicted_rate': _mean(event_p[:, e]),
                    'bias': _mean(event_p[:, e] - (observed_event == e))}
             for e, name in enumerate(('TAKE', 'STOP', 'TIMEOUT'))}
    first['within_60s'] = {'observed_rate': _mean(TIME[y] <= 0), 'predicted_rate': _mean(p[:, TIME <= 0].sum(1))}
    first['within_180s'] = {'observed_rate': _mean(TIME[y] <= 1), 'predicted_rate': _mean(p[:, TIME <= 1].sum(1))}
    hit = observed_event < 2
    first['take_conditional_on_observed_resolution'] = {
        'resolved_rows': int(hit.sum()), 'observed_rate': _mean(observed_event[hit] == 0),
        'predicted_rate_on_same_rows': _mean(event_p[hit, 0] / np.maximum(event_p[hit, :2].sum(1), 1e-15))}
    gain = ry > 0
    gained_p = 1-rp[:, 0]
    return_p = rp[:, 3] + rp[:, 4]
    retained_p = rp[:, 2] + rp[:, 4]
    retention = {
        'states': {name: {'observed_rate': _mean(ry == i), 'predicted_rate': _mean(rp[:, i])}
            for i, name in enumerate(SPEC['retention_states'])},
        'gain1': {'observed_rate': _mean(gain), 'predicted_rate': _mean(gained_p)},
        'gain1_then_return': {'observed_rate': _mean(ry >= 3), 'predicted_rate': _mean(return_p)},
        'gain1_and_retained': {'observed_rate': _mean(np.isin(ry, [2, 4])), 'predicted_rate': _mean(retained_p)},
        'observed_gain1_rows': int(gain.sum()),
        'return_given_observed_gain1': {'observed_rate': _mean(ry[gain] >= 3),
            'predicted_rate_on_same_rows': _mean(return_p[gain] / np.maximum(gained_p[gain], 1e-15))},
        'retained_given_observed_gain1': {'observed_rate': _mean(np.isin(ry[gain], [2, 4])),
            'predicted_rate_on_same_rows': _mean(retained_p[gain] / np.maximum(gained_p[gain], 1e-15))},
        'nll': _mean(-np.log(np.maximum(rp[np.arange(len(ry)), ry], 1e-15))),
    }
    return {'known_rows': len(valid), 'excluded_unknown_rows': len(g)-len(valid),
            'first_event': first, 'retention': retention}


def _loss_comparison(g, pred):
    valid = g.loc[g.full_horizon_known]
    ix = valid.index.to_numpy(int)
    results = {}
    arrays = {}
    for variant in ('geometry', 'sequence'):
        arrays[variant] = row_scores(pred[variant + '__path'][ix], valid.clean_state_index.to_numpy(int))
        ry = valid.retention_state_index.to_numpy(int)
        arrays[variant]['retention_nll'] = -np.log(np.maximum(pred[variant+'__retention'][ix, ry], 1e-15))
        arrays[variant]['clean_q_mse'] = (pred[variant+'__q_clean'][ix] - valid.clean_reward_R.to_numpy(float))**2
    for metric in arrays['sequence']:
        a = arrays['geometry'][metric]; b = arrays['sequence'][metric]
        delta = pd.DataFrame({'date': valid.date.to_numpy(), 'delta': b-a}).groupby('date').delta.mean()
        results[metric] = {'geometry': _mean(a), 'sequence': _mean(b), 'sequence_minus_geometry': _mean(b-a),
            'paired_day_delta': _interval(delta), 'known_rows': int(np.isfinite(a+b).sum())}
    econ = g.loc[g.economic_status.isin(['COMPLETE', 'EMPTY']) & np.isfinite(g.economic_reward_R)]
    eix = econ.index.to_numpy(int); ey = econ.economic_reward_R.to_numpy(float)
    a = (pred['geometry__q_economic'][eix] - ey)**2
    b = (pred['sequence__q_economic'][eix] - ey)**2
    delta = pd.DataFrame({'date': econ.date.to_numpy(), 'delta': b-a}).groupby('date').delta.mean()
    results['economic_q_mse'] = {'geometry': _mean(a), 'sequence': _mean(b),
        'sequence_minus_geometry': _mean(b-a), 'paired_day_delta': _interval(delta), 'known_rows': len(econ)}
    return results


def _decision_metrics(rows):
    selected = rows.loc[rows.selected]
    valid = selected.loc[selected.economic_status.isin(['COMPLETE', 'EMPTY']) & np.isfinite(selected.economic_reward_R)]
    return {'decisions': len(rows), 'selected': len(selected), 'wait': int((~rows.selected).sum()),
        'wait_rate': float((~rows.selected).mean()) if len(rows) else None,
        'dates': int(rows.date.nunique()), 'selected_dates': int(selected.date.nunique()),
        'known_selected': len(valid), 'unknown_selected': len(selected)-len(valid),
        'selected_actions': selected.action_id.value_counts().to_dict(),
        'selected_predicted_economic_mean_R': _mean(selected.predicted_economic_R),
        'known_selected_observed_economic_mean_R': _mean(valid.economic_reward_R),
        'known_selected_predicted_economic_mean_R': _mean(valid.predicted_economic_R),
        'known_selected_economic_bias_R': _mean(valid.predicted_economic_R-valid.economic_reward_R),
        'selected_clean_mean_R': _mean(selected.clean_reward_R)}


def audit(frame, pred, trace, spec_sha256):
    """Pure audit calculation, preserving original prediction row positions."""
    sample = frame.loc[frame.split.eq('test') & ~frame.excluded_main].copy()
    sample['semantic_category'] = categorize(sample)
    if len(sample) and sample.groupby('origin_id').semantic_category.nunique().max() != 1:
        raise AssertionError('Action-dependent past category')
    origins = sample.drop_duplicates('origin_id').copy()
    bin_low = origins.place_bin_nano.to_numpy(np.int64)
    # Integer price2 is authoritative when available, preserving exact edge identity.
    origin2 = origins.price2.to_numpy(np.int64) if 'price2' in origins else np.rint(origins.origin_price.to_numpy(float)*2*1e9).astype(np.int64)
    origins['area_location'] = np.where(origin2 < 2*bin_low, 'below', np.where(origin2 >= 2*(bin_low+10**9), 'above', 'inside'))
    metadata = origins.set_index('origin_id')[['semantic_category', 'phase', 'area_location']]
    choices = []
    for oid, g in sample.groupby('origin_id', sort=False):
        values = pred['sequence__q_economic'][g.index]
        chosen = g.loc[int(g.index[np.argmax(values)])]
        selected = bool(np.max(values) > SPEC['minimum_predicted_economic_R'])
        choices.append({'origin_id': oid, 'date': chosen.date, 'semantic_category': chosen.semantic_category,
            'phase': chosen.phase, 'action_id': chosen.action_id if selected else 'WAIT', 'selected': selected,
            'predicted_economic_R': float(np.max(values)),
            'economic_reward_R': chosen.economic_reward_R if selected else 0.,
            'clean_reward_R': chosen.clean_reward_R if selected else 0.,
            'economic_status': chosen.economic_status if selected else 'WAIT'})
    candidate = pd.DataFrame(choices)
    actual = trace.loc[trace.variant.eq('sequence') & trace.control.eq('model') & trace.split.eq('test')].copy()
    actual = actual.merge(metadata, left_on='origin_id', right_index=True, how='inner', validate='one_to_one')
    cells = []
    for category in CATEGORIES:
        for phase in PHASES:
            oo = origins.loc[origins.semantic_category.eq(category) & origins.phase.eq(phase)]
            g = sample.loc[sample.semantic_category.eq(category) & sample.phase.eq(phase)]
            small = len(oo) < 100 or oo.date.nunique() < 10
            narrative = NARRATIVES[category]
            narrative += (' Фаза DRIVE означает текущий отход от известного края меньше 15% амплитуды ноги.'
                if phase == 'DRIVE' else ' Фаза COUNTER означает уже наблюдённый встречный ход не меньше 15% амплитуды ноги.')
            narrative += ' Категория задана прошлым; различия последующих исходов в этой таблице описательные, причины движения из них не следуют.'
            if small:
                narrative += ' Поддержка мала по заранее установленному порогу: меньше 100 origins или 10 дат; оценки особенно нестабильны.'
            c = {'category': category, 'phase': phase, 'title_ru': TITLES[category], 'narrative_ru': narrative,
                'origins': len(oo), 'action_rows': len(g), 'dates': int(oo.date.nunique()),
                'origins_by_date': oo.groupby('date').size().to_dict(), 'small_support': small,
                'query_area_location_counts': oo.area_location.value_counts().to_dict(),
                'query_area_inside_rate': float(oo.area_location.eq('inside').mean()) if len(oo) else None,
                'ongoing_macro_rate': _mean(oo.x_place_order_ongoing),
                'history_days_mean': _mean(oo.x_place_profile_week_days),
                'completed_approaches_mean': _mean(oo.x_place_order_week_completed),
                'week_mid_dwell_seconds_mean': _mean(oo.x_place_profile_week_mid_dwell_s),
                'actions': {},
                'candidate_decisions': _decision_metrics(candidate.loc[candidate.semantic_category.eq(category)&candidate.phase.eq(phase)]),
                'actual_policy_decisions': _decision_metrics(actual.loc[actual.semantic_category.eq(category)&actual.phase.eq(phase)]),
            }
            for action in ACTIONS:
                ag = g.loc[g.action_id.eq(action)]
                c['actions'][action] = {'origins': len(ag), 'dates': int(ag.date.nunique()),
                    'clean_value': _q_metrics(ag, pred, 'clean'), 'economic_value': _q_metrics(ag, pred, 'economic'),
                    'path': _path_metrics(ag, pred), 'geometry_vs_sequence': _loss_comparison(ag, pred)}
            cells.append(c)
    return {'status': 'COMPLETE_DESCRIPTIVE_SEMANTIC_AUDIT', 'spec_sha256': spec_sha256,
        'interpretation_ru': 'Типы истории заданы только доступными к моменту прогноза счётчиками посещений. Приведены все восемь сочетаний, без выбора прибыльной группы. Это проверка описательности и калибровки уже обученной машины, не причинное объяснение рынка и не подбор новой стратегии.',
        'test_origins': len(origins), 'test_action_rows': len(sample), 'test_dates': sorted(origins.date.unique()),
        'predetermined_cells': len(cells), 'category_origin_counts': origins.semantic_category.value_counts().to_dict(),
        'query_area_location_counts': origins.area_location.value_counts().to_dict(),
        'candidate_decisions': _decision_metrics(candidate), 'actual_policy_decisions': _decision_metrics(actual),
        'cells': cells, 'limits': SPEC['limits']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', required=True)
    args = parser.parse_args()
    study = Path(args.study)
    if not study.is_absolute():
        study = ROOT / study
    if not study.is_dir():
        raise ValueError('Study directory does not exist')
    spec_path = study / 'semantic_audit_spec.json'
    if spec_path.exists():
        old = json.loads(spec_path.read_text(encoding='utf-8'))
        if old['spec'] != SPEC:
            raise ValueError('Existing semantic specification differs; preserve it and use a separate study audit')
    else:
        _write(spec_path, {'written_before_loading_results_utc': datetime.now(timezone.utc).isoformat(),
            'implementation_sha256': _hash(__file__), 'spec': SPEC})
    # The fixed semantic contract above is now on disk before any outcome read.
    names = ['observations.parquet', 'predictions.npz', 'policy_trace.parquet', 'protocol.json']
    hashes = {name: _hash(study/name) for name in names}
    protocol = json.loads((study/'protocol.json').read_text(encoding='utf-8'))
    if protocol['primary_variant'] != 'sequence' or protocol['config']['policy']['minimum_predicted_economic_R'] != .05:
        raise ValueError('Audit requires the declared primary variant and decision threshold')
    frame = pd.read_parquet(study/'observations.parquet')
    with np.load(study/'predictions.npz') as source:
        pred = {name: source[name] for name in source.files if name.startswith(('sequence__', 'geometry__'))}
    if any(len(a) != len(frame) for a in pred.values()):
        raise ValueError('Prediction/observation row mismatch')
    trace = pd.read_parquet(study/'policy_trace.parquet')
    result = audit(frame, pred, trace, _hash(spec_path))
    if len(result['test_dates']) != SPEC['expected_test_dates']:
        raise ValueError('Unexpected test-date count')
    result['sources_sha256'] = hashes
    result['implementation_sha256'] = _hash(__file__)
    result['spec'] = SPEC
    _write(study/'semantic_audit.json', result)
    print(json.dumps({'status': result['status'], 'test_origins': result['test_origins'],
        'cells': len(result['cells']), 'categories': result['category_origin_counts'],
        'candidate_wait_rate': result['candidate_decisions']['wait_rate'],
        'policy_wait_rate': result['actual_policy_decisions']['wait_rate']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
