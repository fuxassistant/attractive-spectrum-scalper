from types import SimpleNamespace

import numpy as np

from experiments.poi_exit_reentry.replay import Tape
from experiments.poi_stall_transfer import paths
from experiments.poi_stall_transfer.paths import live_at_decision


def sample(prices, segments=None):
    bid = np.array(prices, dtype=np.int64) * 10**9
    stamp = np.arange(len(bid), dtype=np.int64) * 10**9
    qty = np.ones_like(bid)
    groups = qty if segments is None else np.array(segments)
    return Tape(stamp, bid, bid + 100_000_000, qty, qty, groups)


def test_standing_protection_precedes_same_time_stall_and_late_prices_do_not_matter():
    parent = SimpleNamespace(exit_ns=0, exit_px=100., side=1, g_risk=2.)
    for tail in [77, 999]:
        tape = sample([100, 100, 98, tail])
        assert live_at_decision(tape, parent, 10**9, 50 * 10**9)
        assert not live_at_decision(tape, parent, 2 * 10**9, 50 * 10**9)


def test_stale_or_reset_book_prevents_intervention():
    parent = SimpleNamespace(exit_ns=0, exit_px=100., side=1, g_risk=2.)
    tape = sample([100, 100], [1, 2])
    assert not live_at_decision(tape, parent, 10**9, 50 * 10**9)
    assert not live_at_decision(sample([100]), parent, 16 * 10**9, 50 * 10**9)


def test_scheduled_timer_closes_before_late_discretionary_order(monkeypatch):
    monkeypatch.setattr(paths, "HORIZON", 2 * 10**9)
    parent = SimpleNamespace(exit_ns=0, exit_px=100., side=1, g_risk=2., parent_cash=3.)
    result = paths.alternatives(sample([100, 100, 101, 99]), parent, 1_950_000_000, 6 * 10**9)
    assert result["close_exit_ns"] == result["hold_exit_ns"] == 2 * 10**9
    assert result["close_cash"] == result["hold_cash"] == 4.
