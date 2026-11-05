import pickle

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from experiments.opening_potential_v1.place import extract_place_features, NS, LEDGER_FIELDS


def tape(times, prices, valid=None, epoch=None, offset=0):
    p = np.rint(np.asarray(prices) * NS).astype(np.int64)
    return pd.DataFrame({'available_ns': np.asarray(times, dtype=np.int64) * NS + offset,
        'bid_nano': p - NS // 20, 'ask_nano': p + NS // 20,
        'valid': True if valid is None else valid, 'epoch': 1 if epoch is None else epoch})


def origins(times, extreme=100.5, side=1, offset=0):
    return pd.DataFrame({'origin_id': [str(i) for i in range(len(times))],
        't_ns': np.asarray(times, dtype=np.int64) * NS + offset,
        'side': side, 'extreme_price': extreme, 'origin_price': extreme})


def run(q, o, date='2026-06-22', history=(), contract='GCQ6'):
    return extract_place_features(q, o, current_date=date, contract=contract, history_days=history)


def test_exact_dwell_is_not_message_count_and_bbo_duration_conserved():
    q = tape([0, 1, 3, 8], [100.1, 100.1, 100.6, 101.2])
    f, state, receipt = run(q, origins([7]))
    assert f.iloc[0].x_place_profile_two_mid_dwell_s == 7
    for kind in ('mid', 'bid', 'ask'):
        assert receipt[kind + '_dwell_s'] == 8
    assert receipt['observed_s'] == 8
    assert state.area(100 * NS)['mid_dwell_s'] == 8


def test_jump_does_not_fabricate_touch():
    f, state, _ = run(tape([0, 1], [99.5, 103.5]), origins([1], 101.5))
    r = f.iloc[0]
    assert r.x_place_profile_two_mid_dwell_s == 0
    assert r.x_place_profile_two_visited == 0
    assert np.isnan(r.x_place_profile_two_age_s)
    assert r.x_place_order_two_jump_over == 1
    assert not len(state.area(101 * NS)['visits'])


def test_macro_completion_is_later_than_micro_exit_and_never_backdated():
    q = tape([0, 1, 2, 3, 4, 5], [98.5, 100.5, 101.3, 100.5, 101.4, 102.1])
    f, state, _ = run(q, origins([1, 2, 4, 5]))
    assert f.x_place_order_two_completed.tolist() == [0, 0, 0, 1]
    assert f.x_place_order_two_arrivals.tolist() == [1, 1, 1, 1]
    assert f.x_place_order_two_micro_exits.tolist() == [0, 1, 2, 2]
    assert f.x_place_order_ongoing.tolist() == [1, 1, 1, 0]
    visit = state.ledger[state.ledger[:, 0] == 100 * NS][0]
    assert tuple(visit[1:5]) == (NS, 5 * NS, 1, 1)
    assert visit[5] == 2 * NS


def test_same_time_profile_can_have_different_ordered_reactions():
    # Two visits of one second each, completed in opposite orders.
    a = tape(range(7), [98.5, 100.5, 102.5, 98.5, 100.5, 98.5, 98.5])
    b = tape(range(7), [98.5, 100.5, 98.5, 98.5, 100.5, 102.5, 102.5])
    fa, _, _ = run(a, origins([6]))
    fb, _, _ = run(b, origins([6]))
    assert fa.x_place_profile_two_mid_dwell_s.iloc[0] == fb.x_place_profile_two_mid_dwell_s.iloc[0] == 2
    assert fa.x_place_order_two_completed.iloc[0] == fb.x_place_order_two_completed.iloc[0] == 2
    assert fa.x_place_order_two_last_pass.iloc[0] == 0
    assert fb.x_place_order_two_last_pass.iloc[0] == 1
    assert fa.x_place_order_two_last_outgoing_change_oriented.iloc[0] == -2
    assert fb.x_place_order_two_last_outgoing_change_oriented.iloc[0] == 2
    profile = [c for c in fa if c.startswith('x_place_profile_')]
    assert_frame_equal(fa[profile], fb[profile])


@pytest.mark.parametrize('mode', ['invalid', 'epoch', 'stale'])
def test_unknown_support_censors_active_approaches(mode):
    if mode == 'invalid':
        q = tape([0, 1, 2, 3], [98.5, 100.5, 100.5, 102.5], valid=[1, 1, 0, 1])
    elif mode == 'epoch':
        q = tape([0, 1, 2, 3], [98.5, 100.5, 100.5, 102.5], epoch=[1, 1, 2, 2])
    else:
        q = tape([0, 1, 60], [98.5, 100.5, 102.5])
    t = int(q.available_ns.iloc[-1] // NS)
    f, state, _ = run(q, origins([t]))
    assert f.x_place_order_two_completed.iloc[0] == 0
    assert f.x_place_order_two_censored.iloc[0] >= 1
    # The epoch case witnesses the place again after restart, so its age is known.
    assert f.x_place_profile_two_age_known.iloc[0] == int(mode == 'epoch')
    assert not len(state.ledger[(state.ledger[:, 0] == 100 * NS) & (state.ledger[:, 3] != 0)])


def test_future_append_and_single_query_prefix_invariance():
    q = tape([0, 1, 2, 3, 4, 5, 6, 100], [98.5, 100.5, 101.3, 100.5, 102.5, 100.5, 98.5, 999.5])
    o = origins([2, 4, 6])
    full, _, _ = run(q, o)
    prefix, _, _ = run(q.iloc[:7], o)
    assert_frame_equal(full, prefix)
    for i in range(len(o)):
        single, _, _ = run(q[q.available_ns <= o.t_ns.iloc[i]], o.iloc[[i]])
        assert_frame_equal(full.iloc[[i]].reset_index(drop=True), single)


def test_time_precision_above_float_integer_range():
    offset = 1_782_086_400_000_000_123
    q = tape([0, 1, 2], [98.5, 100.5, 102.5], offset=offset)
    o = origins([2], offset=offset)
    _, state, _ = run(q, o)
    v = state.ledger[state.ledger[:, 0] == 100 * NS][0]
    assert v[1] == offset + NS and v[2] == offset + 2 * NS
    assert state.ledger.dtype == np.int64


def test_directional_mirror_symmetry():
    q = tape(range(7), [98.5, 100.5, 102.5, 98.5, 100.5, 98.5, 98.5])
    p = (q.bid_nano.to_numpy() + q.ask_nano.to_numpy()) / (2 * NS)
    mirrored = tape(range(7), 201 - p)
    a, _, _ = run(q, origins([6], side=1))
    b, _, _ = run(mirrored, origins([6], side=-1))
    cols = [c for c in a if c.startswith('x_place_') and '_bid_' not in c and '_ask_' not in c]
    assert_frame_equal(a[cols], b[cols])


def test_exact_hysteresis_and_departure_edges_are_symmetric_and_inclusive():
    prices = np.array([98.5, 100.5, 101.2, 102.])
    a, _, _ = run(tape(range(4), prices), origins([2, 3], side=1))
    b, _, _ = run(tape(range(4), 201 - prices), origins([2, 3], side=-1))
    cols = [c for c in a if c.startswith('x_place_') and '_bid_' not in c and '_ask_' not in c]
    assert_frame_equal(a[cols], b[cols])
    assert a.x_place_order_two_completed.tolist() == [0, 1]
    assert a.x_place_order_two_micro_exits.tolist() == [1, 1]


def test_prefix_may_end_before_query_using_only_fresh_supported_persistence():
    q = tape([0, 1, 4, 100], [98.5, 100.5, 102.5, 999.5])
    o = origins([2])
    full, _, _ = run(q, o)
    prefix, state, receipt = run(q.iloc[:2], o)
    assert_frame_equal(full, prefix)
    assert state.end_ns == 2 * NS
    assert receipt['observed_s'] == 2
    assert prefix.x_place_profile_two_mid_dwell_s.iloc[0] == 1
    stale, _, _ = run(q.iloc[:2], origins([50]))
    assert stale.x_place_profile_current_quote_known.iloc[0] == 0
    assert stale.x_place_profile_two_mid_dwell_s.iloc[0] == 30
    assert stale.x_place_profile_two_age_known.iloc[0] == 0


def test_cross_day_absolute_address_and_boundary_unknown():
    _, past, _ = run(tape([0, 1, 2], [98.5, 100.5, 102.5]), origins([2]))
    day = 24 * 3600 * NS
    q = tape([0, 1], [120.5, 120.5], offset=day)
    f, state, _ = run(q, origins([1], offset=day), date='2026-06-23', history=[(past.date, past)])
    r = f.iloc[0]
    assert r.x_place_profile_two_mid_dwell_s == 1
    assert r.x_place_order_two_pass_with == 1
    assert r.x_place_profile_two_days == 2
    assert r.x_place_profile_two_age_known == 0
    assert r.x_place_profile_two_calendar_coverage < .001
    assert r.x_place_profile_two_within_files_coverage == 1
    assert pickle.loads(pickle.dumps(state)).contract == state.contract


def test_missing_expected_weekday_and_contract_changes_reset():
    _, past, _ = run(tape([0, 1, 2], [98.5, 100.5, 102.5]), origins([2]))
    day = 24 * 3600 * NS
    for date, contract in [('2026-06-24', 'GCQ6'), ('2026-06-23', 'GCZ6')]:
        f, _, receipt = run(tape([0, 1], [120.5, 120.5], offset=day), origins([1], offset=day),
            date=date, contract=contract, history=[(past.date, past)])
        assert f.x_place_profile_week_days.iloc[0] == 1
        assert receipt['history_dates'] == []


def test_week_window_capped_at_four_prior_weekdays_and_weekend_unknown():
    history = []
    dates = ['2026-06-22', '2026-06-23', '2026-06-24', '2026-06-25', '2026-06-26', '2026-06-29']
    for i, date in enumerate(dates):
        offset = (i if i < 5 else 7) * 24 * 3600 * NS
        f, state, receipt = run(tape([0, 1, 2], [98.5, 100.5, 102.5], offset=offset),
            origins([2], offset=offset), date=date, history=history)
        history.append((date, state))
    assert f.x_place_profile_two_days.iloc[0] == 2
    assert f.x_place_profile_week_days.iloc[0] == 5
    assert receipt['history_dates'] == dates[1:5][::-1]
    assert f.x_place_profile_week_mid_dwell_s.iloc[0] == 5


def test_open_file_end_never_becomes_completed_visit_and_no_backdating_censor():
    f, state, _ = run(tape([0, 1, 2], [98.5, 100.5, 100.5]), origins([2]))
    assert f.x_place_order_two_censored.iloc[0] == 0
    assert f.x_place_order_ongoing.iloc[0] == 1
    assert state.area(100 * NS)['censored'] == 1
    assert state.area(100 * NS)['completed'] == 0


def test_order_preserved_and_float_clock_rejected():
    q = tape([0, 1, 2], [98.5, 100.5, 102.5])
    o = origins([2, 1])
    f, _, _ = run(q, o)
    assert f.origin_id.tolist() == o.origin_id.tolist()
    q.available_ns = q.available_ns.astype(float)
    with pytest.raises(ValueError, match='Integer'):
        run(q, o)


def test_empty_origins_can_prepare_compact_history():
    _, state, _ = run(tape([0, 1], [100.5, 101.5]), origins([]))
    assert state.observed_ns == NS
    assert state.ledger.shape[1] == len(LEDGER_FIELDS)
