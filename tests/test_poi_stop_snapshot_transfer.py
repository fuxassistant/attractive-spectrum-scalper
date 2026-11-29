import numpy as np

from experiments.poi_persistence.transfer import Day, NS
from experiments.poi_stop_evidence.transfer_snapshot import stop_paths


def test_transfer_uses_geometric_or_paid_wall_and_public_spread_then_prices_actual_secondary_fills():
    anchor = 1800 * NS
    t = np.arange(anchor - 301 * NS, anchor + 301 * NS, NS // 10, dtype=np.int64)
    mid = np.where(t < anchor + 2 * NS, 100., 99.5)
    raw = np.column_stack([t, np.rint((mid - .1) * NS), np.rint((mid + .1) * NS),
                           np.full(len(t), 1), np.full(len(t), 1), np.full(len(t), 2)]).astype(np.int64)
    native = Day(raw)
    stop = dict(ts=anchor, decision_ns=anchor + NS, first_end_ns=anchor + 2 * NS,
                side=1, risk=.50, width=1., oneshot=-.70)
    zone, paid = list(stop_paths("2026-09-02", native, stop))
    assert zone["variant"] == "zone" and paid["variant"] == "paid"
    assert zone["wall"] == 100. and paid["wall"] == 100.1
    assert zone["signal"] == paid["signal"] == "acceptance"
    assert zone["decision_ns"] == anchor + 5 * NS
    np.testing.assert_allclose([zone["wall_gap_r"], paid["wall_gap_r"], zone["spread_now_r"]],
                               [-1., -1.2, .4], atol=1e-12)
    assert zone["same_entry_ns"] == zone["decision_ns"] + NS // 10
    np.testing.assert_allclose([zone["same_incremental_pnl"], zone["flip_incremental_pnl"]], [-.2, -.2])
