import numpy as np
import pandas as pd
import pytest

from spectrum.features import build_bricks


NS = 10**9


def build(times, prices, trades=(), reversal_steps=2, end=None):
    trade_t, qty, side = zip(*trades) if trades else ([], [], [])
    return build_bricks(
        np.asarray(times, dtype="int64") * NS, np.rint(np.asarray(prices) * NS).astype("int64"),
        np.asarray(trade_t, dtype="int64") * NS, np.array(qty, dtype="int64"),
        np.array(side, dtype="int8"), reversal_steps=reversal_steps,
        end_ns=None if end is None else end * NS,
    )


def test_two_step_reversal_and_one_step_variant():
    r = build([0, 1, 2, 3, 4], [100., 101., 102., 101., 100.])
    assert r.complete.tolist() == [True, True, True, False]
    assert r.open_px.tolist() == [100., 101., 101., 100.]
    assert r.close_px.tolist() == [101., 102., 100., 100.]
    assert r.end_ns.tolist() == [NS, 2*NS, 4*NS, 4*NS]
    assert r.progress_ticks.tolist() == [10., 10., -20., 0.]
    alt = build([0, 1, 2, 3, 4], [100., 101., 102., 101., 100.], reversal_steps=1)
    assert alt[alt.complete].close_px.tolist() == [101., 102., 101., 100.]


def test_jump_and_partial_preserve_volume_and_actual_price_response():
    r = build([0, 1, 2, 3, 4], [100., 100.5, 100.25, 103.5, 103.25],
              [(0, 1000, 1), (1, 4, 1), (2, 5, -1), (3, 3, 0), (4, 8, 1)])
    jump, rem = r.iloc[0], r.iloc[1]
    assert jump.batch_size == 3 and jump.volume == 12
    assert (jump.open_px, jump.close_px, jump.first_mid, jump.last_mid) == (100.,103.,100.,103.5)
    assert (jump.path_ticks,jump.progress_ticks) == (40.,35.)
    assert jump.ticks_per_100_contracts == pytest.approx(3500/12)
    assert jump.contracts_per_net_tick == pytest.approx(12/35)
    assert (jump.buy,jump.sell,jump.unknown,jump.trade_count) == (4,5,3,3)
    assert (jump.early_volume,jump.late_volume) == (4,8)
    assert jump.early_imbalance == 1 and jump.late_imbalance == -5/8
    assert jump.early_progress_ticks == 5 and jump.late_progress_ticks == 30
    assert not rem.complete and rem.close_px == rem.last_mid == 103.25
    assert rem.volume == 8 and rem.progress_ticks == -2.5


def test_prefix_invariance_trade_clock_ties_and_first_price_of_fresh_segment():
    early = build([0,1,2,2], [10,10.75,12.2,11.2], [(1,5,1),(2,3,-1)])
    whole = build([0,1,2,2,3], [10,10.75,12.2,11.2,8.4], [(1,5,1),(2,3,-1),(3,19,0)])
    pd.testing.assert_frame_equal(early[early.complete], whole[whole.complete].iloc[:1])
    assert early.iloc[0].batch_size == 1 and early.iloc[0].volume == 8
    reset = build([10,11], [50.55,50.3], [(6,60,-1),(10,10,1),(11,6,-1)])
    assert reset.anchor_px.tolist() == [50.55] and reset.volume.tolist() == [6]
    assert reset.iloc[0].progress_ticks == pytest.approx(-2.5)


def test_stationary_with_volume_and_price_move_without_volume_are_distinct():
    r = build([0,1,2],[35,36,36],[(2,200,1)],end=3)
    assert np.isnan(r.iloc[0].ticks_per_100_contracts) and np.isnan(r.iloc[0].imbalance)
    assert r.iloc[1].ticks_per_100_contracts == 0
    assert np.isnan(r.iloc[1].contracts_per_net_tick)
    assert r.iloc[1].volume == 200 and r.iloc[1].duration_s == 2


@pytest.mark.parametrize("steps", [1, 2])
def test_independent_expanded_grid_and_volume_account(steps):
    rng = np.random.default_rng(576)
    mid = np.r_[5000, 5000 + rng.integers(-75, 76, 500).cumsum()]
    qty = rng.integers(1, 11, len(mid))
    sign = rng.integers(-1, 2, len(mid))
    clock = np.arange(len(mid), dtype="int64")
    rows = build_bricks(clock, mid, clock, qty, sign, step_nano=30,
                        tick_nano=1, reversal_steps=steps)
    ref = []
    previous_close = mid[0]
    direction = 0
    for at, observed in enumerate(mid):
        while True:
            above = previous_close + 30 * (steps if direction == -1 else 1)
            below = previous_close - 30 * (steps if direction == 1 else 1)
            if observed >= above:
                direction, previous_close = 1, above
            elif observed <= below:
                direction, previous_close = -1, below
            else:
                break
            ref.append((at, previous_close))
    expanded = []
    for r in rows.itertuples():
        if not r.complete:
            continue
        origin = round(r.open_px * NS)
        expanded.extend((r.end_ns, origin + k * r.direction * 30)
                        for k in range(1, r.batch_size + 1))
    assert expanded == ref
    assert rows.volume.sum() == qty[1:].sum()
    for name, code in (("buy", 1), ("sell", -1), ("unknown", 0)):
        assert rows[name].sum() == qty[1:][sign[1:] == code].sum()
        assert np.array_equal(rows[name], rows["early_"+name] + rows["late_"+name])
    assert rows.progress_ticks.sum() == mid[-1] - mid[0]
    assert rows.path_ticks.sum() == np.abs(np.diff(mid)).sum()
    assert rows.trade_count.sum() == len(mid) - 1


@pytest.mark.parametrize("times,prices,trades,steps", [
    ([2,1],[100,101],[],2), ([0],[100],[(1,-3,1)],2),
    ([0],[100],[(1,3,2)],2), ([0],[100],[],3),
])
def test_bad_stream_rejected(times,prices,trades,steps):
    with pytest.raises(ValueError):
        build(times,prices,trades,reversal_steps=steps)
