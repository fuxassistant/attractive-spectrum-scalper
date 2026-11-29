"""Post-hoc controls still require causal clocks and exact protected marginals."""
import numpy as np
import pandas as pd
import pytest

from experiments.adaptive_learning_v1.controls import (
    EVENT_INDEX, admitted_queries, expanding_indices, first_eligible,
    preserve_event_mass, restored_transform, segment_catalog,
)
from experiments.relative_episode_v1.loss import distribution_marginals


def stamp(time):
    return int(pd.Timestamp(time, tz='UTC').value)


def row(ident, day, hour='08:00', *, episode=None, split='validation', known=True,
        excluded=False, symbol='GCQ6', scale='local', phase='DRIVE'):
    t = stamp(f'{day} {hour}')
    return dict(origin_id=ident, episode_id=episode or ident, ordinary_session_date=day,
                date=day, t_ns=t, release_ns=t + 300_000_000_000, horizon=300,
                split=split, known=known, excluded_main=excluded, symbol=symbol,
                scale=scale, phase=phase)


def test_projection_preserves_event_and_direction_but_retains_adapted_shapes():
    rng = np.random.default_rng(63)
    p, q = rng.dirichlet(np.ones(73), 12), rng.dirichlet(np.ones(73), 12)
    saved_p, saved_q = p.copy(), q.copy()
    projected = preserve_event_mass(q, p)
    pm, qm, projected_m = (distribution_marginals(a) for a in (p, q, projected))
    np.testing.assert_allclose(projected_m['event'], pm['event'], atol=5e-16)
    np.testing.assert_allclose(projected.sum(1), 1, atol=5e-16)
    np.testing.assert_allclose(projected_m['event'][:, 1] / projected_m['event'][:, 1:].sum(1),
                               pm['event'][:, 1] / pm['event'][:, 1:].sum(1), atol=5e-16)
    for event in range(3):
        group = EVENT_INDEX == event
        np.testing.assert_allclose(projected[:, group] / projected_m['event'][:, event, None],
                                   q[:, group] / qm['event'][:, event, None], atol=5e-16)
    assert not np.allclose(projected_m['event_time'], pm['event_time'])
    np.testing.assert_array_equal(p, saved_p)
    np.testing.assert_array_equal(q, saved_q)
    np.testing.assert_allclose(preserve_event_mass(projected, p), projected, atol=5e-16)


def test_projection_rejects_undefined_event_shape():
    p = np.full((1, 73), 1/73)
    q = p.copy(); q[:, EVENT_INDEX == 1] = 0; q /= q.sum(1, keepdims=True)
    with pytest.raises(ValueError, match='positive mass'):
        preserve_event_mass(q, p)


def test_first_issuance_not_replaced_when_earlier_label_unknown():
    f = pd.DataFrame([
        row('early', '2026-07-13', episode='episode', known=False),
        row('later', '2026-07-13', '09:00', episode='episode'),
        row('valid', '2026-07-13', '10:00'),
        row('training', '2026-07-10', split='train'),
    ])
    np.testing.assert_array_equal(first_eligible(f), [2])


def test_expanding_retains_older_days_and_resets_at_missing_day_contract_and_exclusion():
    f = pd.DataFrame([
        row('a', '2026-07-13'), row('b', '2026-07-14'), row('c', '2026-07-15'),
        row('gap', '2026-07-17'), row('weekend', '2026-07-20'),
        row('contract', '2026-07-21', symbol='GCZ6'),
        row('excluded', '2026-07-22', symbol='GCZ6', excluded=True),
        row('after', '2026-07-23', symbol='GCZ6'),
    ])
    segments, reasons, starts = segment_catalog(f)
    first = first_eligible(f)
    np.testing.assert_array_equal(expanding_indices(f, first, segments, '2026-07-15', stamp('2026-07-15 12:00')), [0, 1, 2])
    np.testing.assert_array_equal(expanding_indices(f, first, segments, '2026-07-20', stamp('2026-07-20 12:00')), [3, 4])
    np.testing.assert_array_equal(expanding_indices(f, first, segments, '2026-07-21', stamp('2026-07-21 12:00')), [5])
    np.testing.assert_array_equal(expanding_indices(f, first, segments, '2026-07-23', stamp('2026-07-23 12:00')), [7])
    assert reasons['2026-07-17'] == 'MISSING_PREVIOUS_WEEKDAY'
    assert reasons['2026-07-21'] == 'CONTRACT_CHANGE'
    assert reasons['2026-07-23'] == 'EXCLUDED_PREVIOUS_DAY'
    assert starts[segments['2026-07-15']] == '2026-07-13'


def test_expanding_strict_release_and_future_poison_invariance():
    f = pd.DataFrame([row('a', '2026-07-13'), row('b', '2026-07-14'),
                      row('future', '2026-07-14', '13:00', known=False)])
    segments, _, _ = segment_catalog(f)
    clock = stamp('2026-07-14 08:05')
    np.testing.assert_array_equal(expanding_indices(f, first_eligible(f), segments, '2026-07-14', clock), [0])
    np.testing.assert_array_equal(expanding_indices(f, first_eligible(f), segments, '2026-07-14', clock + 1), [0, 1])
    f.loc[2, 'known'] = True
    np.testing.assert_array_equal(expanding_indices(f, first_eligible(f), segments, '2026-07-14', clock), [0])


def test_query_guard_separates_same_episode_and_stratum_support():
    f = pd.DataFrame([row('a', '2026-07-13', episode='same'),
                      row('later', '2026-07-13', '09:00', episode='same'),
                      row('new', '2026-07-13', '10:00'),
                      row('broad', '2026-07-13', '11:00', scale='broad')])
    keep, reasons, _ = admitted_queries(f, np.array([0]), np.array([1, 2, 3]), 'FITTED', 1)
    np.testing.assert_array_equal(keep, [False, True, False])
    assert list(reasons) == ['QUERY_EPISODE_IN_HISTORY', '', 'STRATUM_SUPPORT']


def test_restores_exact_transform_without_new_training():
    receipt = dict(columns=['a'], median=[3.], std=[2.], fit_source='original training split only')
    t = restored_transform(receipt)
    frame = pd.DataFrame({'a': [3., 7., np.nan], 'scale': ['local'] * 3, 'phase': ['DRIVE'] * 3})
    x = t.transform(frame)
    np.testing.assert_allclose(x[:, 4], [0., np.tanh(1.), 0.])
    np.testing.assert_array_equal(x[:, 5], [0., 0., 1.])
