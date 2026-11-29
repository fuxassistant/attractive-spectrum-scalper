import numpy as np

from experiments.poi_exit_reentry.precommit import branch


def test_armed_orders_use_opposite_bbo_and_charge_second_leg_its_spread():
    t = np.arange(7,dtype=np.int64)*100_000_000
    b = np.array([100.,100.,101.,103.,102.,101.,100.])
    a = b+.3
    qty = np.full(7,3)
    x = branch(t,b,a,qty,qty,0,1,1.,2.,1)
    assert x["same_reason"]=="target"
    assert np.isclose(x["hold"],2.) and np.isclose(x["new_same"],1.7)
    assert np.isclose(x["add"],3.7)
    assert np.isclose(x["reverse"],-3.3)
    assert x["same_exit_ns"]==t[4]


def test_early_exit_remains_known_when_later_tape_is_censored():
    t = np.arange(4,dtype=np.int64)*100_000_000
    b = np.array([100.,99.,98.,98.])
    a = b+.2
    qty = np.ones(4,int)
    x = branch(t,b,a,qty,qty,0,1,1.,8.,60)
    assert x["same_reason"]=="stop" and np.isnan(x["reverse"])
    assert not x["add_depth_ok"] and not x["reverse_depth_ok"]
