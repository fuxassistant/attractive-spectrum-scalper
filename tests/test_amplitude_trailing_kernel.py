import numpy as np
import pytest

from experiments.amplitude_oracle_v1 import kernel as fixed
from experiments.amplitude_trailing_v1 import kernel as trailing


def replay(times, mids, variants, *, side=1, spread=0., horizon=8., latency=100.,
           fee=.3, risk=1., stop=95., target=110., offset=0, max_gap_s=5.):
    times = np.rint(np.array(times)*fixed.NS).astype(np.int64)
    mids = np.array(mids,dtype=float)
    bid, ask = mids-spread/2, mids+spread/2
    i = np.searchsorted(times,offset,"right")-1
    paid = ask[i] if side == 1 else bid[i]
    result = trailing.run_exits(times,bid,ask,0,offset,side,paid,target,stop,horizon,risk,
                                variants,latency,fee,max_gap_s)
    return [dict(zip(trailing.RESULT_COLUMNS,row)) for row in result]


def test_inactive_trailing_is_identical_to_source_order_for_random_native_tape():
    rng = np.random.default_rng(9218)
    for side in (-1,1):
        for grace, extra in ((0., 0.), (1.2, .4)):
            for _ in range(8):
                t = np.arange(150,dtype=np.int64)*100_000_000
                mid = 100+np.cumsum(rng.choice([-.2,0,.2],len(t)))
                bid, ask = mid-.05,mid+.05
                edge = mid[0]-.2*side
                target = edge+side*.8
                stop = edge-side*.6
                plan = [[side,edge,0,target,stop,4,grace,extra]]
                raw = fixed.run_plans(t,bid,ask,0,plan,entry_ttl_s=2.,latency_ms=100.)
                if raw[0,0] != 1:
                    continue
                variants = [[grace,extra,-1,0,np.nan,0],[grace,extra,1e6,1,0,0]]
                exits = trailing.run_exits(t,bid,ask,0,int(raw[0,9]),side,raw[0,7],target,stop,
                                           4,1,variants)
                np.testing.assert_allclose(exits[:,:12],np.repeat(raw,2,axis=0),rtol=0,atol=1e-8)
                np.testing.assert_array_equal(exits[:,12],[0,0])


def test_breakeven_adds_fee_but_inflight_stop_fills_below_floor():
    rows = replay([0,1,1.1,2,2.05,2.1,3],[100,101,101,100.3,99,99.5,101],
                  [[0,0,.5,5,0,0]])
    r = rows[0]
    assert r["activation_offset_ns"] == 1.1e9
    assert r["stop_at_exit"] == pytest.approx(100.3)
    assert r["exit_price"] == 99.5
    assert r["reason"] == 12 and r["net"] == pytest.approx(-.8)
    assert r["mae"] == 1 and r["giveback"] == 2


def test_floor_must_fit_and_unaccepted_amendment_cannot_trigger():
    r, = replay([0,1,1.05,2,3],[100,101,100.2,100.6,100.6],
                [[0,0,.1,2,.5,0]],horizon=3)
    # Requested net floor +0.5 implies stop 100.8. First request is stale on
    # arrival; later mark 100.6 does not permit that protective order.
    assert r["reason"] == 7 and r["activated"] == 0 and r["stop_at_exit"] == 95


def test_age_gate_requires_current_net_at_first_eligible_decision():
    r, = replay([0,1,2,4,6],[100,103,100.2,100.2,100.2],[[0,0,1,.4,0,3]],
                horizon=6)
    assert r["mfe"] == 3 and r["activated"] == 0
    # A clock can become eligible during a quiet, still-supported period.
    r, = replay([0,1,3,4],[100,103,103,103],[[0,0,1,.5,0,2]],horizon=4)
    assert r["activation_offset_ns"] == 2.1e9


def test_grace_on_tightened_stop_recovers_and_extra_guard_is_executable():
    times = [0,1,1.1,2,2.5,3,3.5,3.55,3.6,5]
    mids = [100,102,102,100.9,101.7,100.9,100.2,99.2,99.8,99.8]
    soft, hard = replay(times,mids,[[1,.6,1,1,np.nan,0],[0,0,1,1,np.nan,0]])
    assert soft["stop_at_exit"] == hard["stop_at_exit"] == 101
    assert soft["reason"] == 14 and soft["exit_offset_ns"] == 3.6e9
    assert hard["reason"] == 12 and hard["exit_offset_ns"] == 2.1e9
    assert soft["giveback"] == pytest.approx(2.8)


def test_grace_timer_beats_no_tick_and_share_of_tick_rounding():
    r, = replay([0,1,2,4],[100,102,100.75,100.75],
                [[.75,0,.5,.86,np.nan,0]],horizon=4)
    assert r["stop_at_exit"] == pytest.approx(101.2)
    assert r["reason"] == 13 and r["exit_offset_ns"] == 2.85e9


def test_mirror_and_monotonic_stop_across_causal_prefix_horizons():
    times = [0,1,2,3,4,5,6]
    mids = np.array([100,101.2,101.7,101.4,102,103.5,102.9])
    levels = []
    for horizon in [1.5,2.5,3.5,4.5,5.5]:
        args = [[0,0,.4,1,0,0]]
        long, = replay(times,mids,args,horizon=horizon,spread=.2)
        short, = replay(times,200-mids,args,side=-1,stop=105,target=90,
                        horizon=horizon,spread=.2)
        assert long["reason"] == short["reason"] == 7
        for field in ("net","mae","mfe","giveback","activated","stop_updates","activation_offset_ns"):
            assert long[field] == pytest.approx(short[field])
        assert long["stop_at_exit"] + short["stop_at_exit"] == pytest.approx(200)
        levels.append(long["stop_at_exit"])
    assert levels == sorted(levels) and len(set(levels)) > 2


def test_venue_timeout_preempts_stop_arrival_and_unsupported_paths_censored():
    r, = replay([0,1,1.1,2,2.1,3],[100,102,102,100,99,111],
                [[0,0,.5,1,np.nan,0]],horizon=2.1)
    assert r["reason"] == 7 and r["hold_s"] == 2.1
    unknown, = replay([0,1,8],[100,102,102],[[0,0,.5,1,0,0]],horizon=5,max_gap_s=2)
    assert unknown["status"] == 2 and unknown["reason"] == 8
    assert np.isnan(unknown["net"]) and np.isnan(unknown["stop_at_exit"])
    with pytest.raises(ValueError,match="entry price"):
        ts = np.array([0,1,2],dtype=np.int64)
        px = np.full(3,100.)
        trailing.run_exits(ts,px,px,0,1,1,99,105,97,3,1,[[0,0,-1,0,np.nan,0]])
