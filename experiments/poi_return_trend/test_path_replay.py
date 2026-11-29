import numpy as np
import pandas as pd
import pytest

from .path_replay import NS, account, persistence, trace, trend_side
from .profile import standardized
from .mirror import hits


@pytest.mark.parametrize("sign", [-1,1])
def test_nested_excursions_reset_at_first_actual_return(sign):
    t = np.arange(7,dtype="int64")*NS
    mid = 100 + sign*np.array([2.,3.,5.,.5,8.,.5,1.])
    reached, stop, outcome = trace(t,t,mid,np.ones(7,dtype=int),0,sign,100.,6*NS)
    assert list(reached) == [0,2*NS,-1]
    assert stop == 3*NS and outcome == 1


def test_gap_and_jump_are_uncertain():
    t = np.arange(4,dtype="int64")*NS
    mid = np.array([2.,4.,-1.,0.])
    assert trace(t,t,mid,np.ones(4,dtype=int),0,1,0.,3*NS)[2] == -1
    assert trace(t,t,mid,np.array([1,1,2,2]),0,1,0.,3*NS)[2] == -2


def test_first_return_after_resolution_includes_far_lip_and_does_not_bridge_gap():
    t = np.arange(5,dtype="int64")*NS
    mid = np.array([-2.,-1.,-.5,-2.,-1.])
    assert persistence(t,t,mid,np.ones(5,dtype=int),0,-1,0.,4*NS)==(2.,"BACK")
    assert persistence(t,t,mid,np.array([1,1,2,2,2]),0,-1,0.,4*NS)==(1.,"GAP")


def test_forward_placebo_uses_actual_overshoot_and_equal_width():
    t = np.arange(6,dtype="int64")*NS
    # Start at 2.5, so the mirror of center 0 is 5.0, with near lip 4.5.
    mid = np.array([2.5,4.,4.5,1.8,.5,0.])
    assert hits(t,t,mid,np.ones(6,dtype=int),0,5*NS,0.)==(4*NS,2*NS)


def test_consensus_ignores_missing_and_opposing_slope():
    assert trend_side(np.array([1.,-1.,np.nan,1.]),np.array([1.,-2.,1.,-1.])).tolist()==[1,-1,0,0]


def test_unknown_fill_blocks_daily_account():
    f = pd.DataFrame(dict(day=["D","D","E"],signal_ns=[1,5,1],event_id=["a","b","c"],
                 pnl=[np.nan,4.,1.],known=[False,True,True],exit_ns=[-1,6,2],side=[1,1,-1]))
    assert account(f).event_id.tolist()==["a","c"]


def test_case_mix_equalization_discards_single_sided_cell():
    f = pd.DataFrame(dict(distance_band=[0]*12+[1]*20,time_band=0,
                         flag=[True]*6+[False]*6+[True]*20,outcome=[1]*6+[0]*6+[0]*20))
    assert standardized(f)==(6,1.)
