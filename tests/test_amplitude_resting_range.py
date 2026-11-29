from types import SimpleNamespace
import numpy as np
from experiments.amplitude_trailing_v1 import resting_range as rr


def tape():
    ts=np.array([0,100_000_000,2_000_000_000,2_100_000_000,2_200_000_000,540_000_000_000],dtype=np.int64)
    bid=np.array([100.,100.,97.8,98.2,97.4,100.])
    return SimpleNamespace(t_ns=ts,bid=bid,ask=bid+.2)


def test_resting_target_cancel_and_cross_take_two_latencies():
    d=tape();a=dict(side=1,stop_level=98.,target_level=103.)
    meta=rr.arrange(d,np.array([len(d.t_ns)]),a,0)
    assert meta["send"] and meta["place"]==100_000_001
    assert meta["cancel"]==2_100_000_000 and meta["exit_ns"]==2_200_000_000
    net,mae,dd=rr.mark_outcome(d,1,0,100.,meta["exit_ns"],97.4)
    assert np.isclose(net,-2.9) and np.isclose(mae,2.6) and np.isclose(dd,2.6)


def test_marketable_target_uses_actual_quote_at_arrival():
    d=tape();d.bid[1]=103.4;d.ask[1]=103.6
    r=rr.arrange(d,np.array([len(d.t_ns)]),dict(side=1,stop_level=98.,target_level=103.),0)
    assert not r["send"] and r["proof"]=="marketable_tp" and r["px"]==103.4


def test_forced_close_allows_time_to_flatten():
    d=tape();d.bid[:]=100.;d.ask[:]=100.2
    a=dict(side=-1,stop_level=104.,target_level=97.)
    r=rr.arrange(d,np.array([len(d.t_ns)]),a,0)
    assert r["send"] and r["cancel"]==540*rr.NS-rr.LAT and r["exit_ns"]==540*rr.NS
