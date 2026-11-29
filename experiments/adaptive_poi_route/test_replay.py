import numpy as np
import pandas as pd
import pytest

from experiments.landmark_level_routes.paths import LAT, NS
from .build import select_poi
from .replay import accepted_attempts, evaluate_arm


def synthetic(clocks_ms, bids, asks, segments=None):
    t = np.asarray(clocks_ms, dtype=np.int64) * 1_000_000
    seg = np.ones(len(t), dtype=np.int32) if segments is None else np.array(segments, dtype=np.int32)
    return t, t, np.asarray(bids), np.asarray(asks), seg


def test_acceptance_timer_and_rearming():
    t = np.array([0, 10, 40, 41, 60, 80, 90, 95, 126]) * NS
    z = np.array([.5, 1., .9, 1., 1.5, 1.5, -2, 1.1, 1.1])
    expected = [(0, 71*NS, 1), (95*NS, 125*NS, 2)]
    assert list(accepted_attempts(t, z, 0, t[-1])) == expected
    assert list(accepted_attempts(t[:6], z[:6], 0, t[5])) == expected[:1]


@pytest.mark.parametrize('side', [1, -1])
def test_target_crossed_then_fill_after_latency(side):
    # Arrival earns the trade the new ask. Bid touches the target, then backs off before fill.
    b = np.array([1000, 1001, 1025, 1044, 1030, 1020])
    a = b + 3
    if side < 0:
        b, a = 2000-a, 2000-b
    tape = synthetic([0, 100, 350, 500, 570, 700], b, a)
    result = evaluate_arm(tape, 0, side, NS)
    assert result['known'] and result['status'] == 'TAKE'
    assert result['entry_ns'] == LAT and result['trigger_ns'] == 500_000_000
    assert result['exit_ns'] == 600_000_000
    assert result['pnl'] == pytest.approx(2.6)
    assert result['mfe'] == pytest.approx(4.) and result['mae'] == pytest.approx(.3)


def test_gap_before_exit_fill_is_unresolved():
    data = synthetic([0, 100, 200, 260, 320], [1000, 1000, 1043, 1030, 1030],
                     [1003, 1003, 1046, 1033, 1033], [1, 1, 1, 2, 2])
    r = evaluate_arm(data, 0, 1, NS)
    assert r['status'] == 'GAP' and not r['known'] and np.isnan(r['pnl'])
    assert r['entry_ns'] == LAT and r['trigger_ns'] == 200_000_000 and r['exit_ns'] == -1


def test_deadline_does_not_assume_future_trigger_price():
    data = synthetic([0, 100, 200, 300, 400], [1000, 1000, 1001, 1044, 1010],
                     [1002, 1002, 1003, 1046, 1012])
    r = evaluate_arm(data, 0, 1, 300_000_000)
    assert r['status'] == 'TIME' and r['exit_ns'] == 400_000_000
    assert r['pnl'] == pytest.approx(.8)
    assert r['mfe'] == pytest.approx(4.2)


def test_take_level_ignores_later_birth_and_requires_executable_clearance():
    births = pd.DataFrame(dict(bank=['clock']*4, published=[3, 2, 12, 1], bin=[202, 204, 203, 204],
                               source=['L']*4,kind=['high']*4,day=['Tue', 'Tue', 'Tue', 'Mon']))
    value, distance, published, _, support = select_poi(births, 'clock', 10, 100.3, 1, .5)
    assert value == 101.5 and published == 2 and support == 2
    assert distance == pytest.approx(1.2)
