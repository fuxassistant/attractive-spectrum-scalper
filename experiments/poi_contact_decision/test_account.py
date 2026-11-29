import numpy as np
import pandas as pd

from account import occupy, drawdown, contributions, Replay, TIMEOUT_PLUS_LATENCY


def test_queue_simultaneous_and_exact_release_in_priority_order():
    signal = np.array([10, 10, 12, 15, 19, 21])
    ends = np.array([15, 11, 13, 21, 20, 29])
    assert occupy(signal, ends).tolist() == [True, False, False, True, False, True]


def test_earlier_close_can_displace_a_later_original_trade():
    signal = np.array([1, 5, 9, 11])
    old = occupy(signal, np.array([9, 11, 15, 20]))
    new = occupy(signal, np.array([5, 11, 15, 20]))
    assert old.tolist() == [True, False, True, False]
    assert new.tolist() == [True, True, False, True]
    result = contributions(old, np.array([2., 3., 4., 5.]), new, np.array([1., 3., 4., 5.]))
    assert result['shared_delta'] == -1.
    assert result['added_cash'] == 8.
    assert result['removed_cash'] == 4.
    assert result['known_sum_delta'] == 3.


def test_shared_unknown_is_disclosed():
    result = contributions(np.array([True]), np.array([np.nan]), np.array([True]), np.array([2.]))
    assert result['one_sided_known_delta'] == 2.
    assert result['shared_delta'] == 0.
    assert result['one_sided_known'] == 1


def test_realized_drawdown_includes_opening_zero():
    assert drawdown(np.array([-3., 5., -4., 1.])) == 4.
    assert drawdown(np.array([-2.])) == 2.
    assert drawdown(np.array([])) == 0.


def test_gap_keeps_unknown_cash_and_reserves_full_deadline():
    end = 30 + TIMEOUT_PLUS_LATENCY
    source = pd.DataFrame(dict(origin_id=[4, 9, 20], date=["d"] * 3, signal_ns=[20, 200, end],
        entry_ns=[30, 210, end+10], decision_ns=[50, -1, -1], eligible=[True, False, False],
        hold_exit_ns=[600, 400, end+30], hold_cash=[1., -3., 4.],
        close_exit_ns=[-1, -1, -1], close_cash=[np.nan]*3))
    replay = Replay(source)
    picked, cash, daily, missing = replay.simulate(np.array([True, False, False]), check=True)
    assert picked.tolist() == [True, False, True]
    assert np.isnan(cash[0])
    assert daily.tolist() == [4.]
    assert missing.tolist() == [1]


def test_shadow_reserves_original_slot_after_an_observed_early_close():
    source = pd.DataFrame(dict(origin_id=[1, 2, 3], date=["d"] * 3, signal_ns=[10, 50, 100],
        entry_ns=[11, 51, 101], decision_ns=[20, -1, -1], eligible=[True, False, False],
        hold_exit_ns=[100, 75, 130], hold_cash=[2., -5., 3.],
        close_exit_ns=[25, -1, -1], close_cash=[4., np.nan, np.nan]))
    early = np.array([True, False, False])
    unlocked = Replay(source).simulate(early, check=True)
    locked = Replay(source, shadow=True).simulate(early, check=True)
    assert unlocked[0].tolist() == [True, True, True]
    assert locked[0].tolist() == [True, False, True]
    assert locked[2].tolist() == [7.]
