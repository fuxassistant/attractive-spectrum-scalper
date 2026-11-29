import numpy as np
import pytest
from experiments.landmark_level_routes.paths import NS
from experiments.poi_reversal_cost.replay import detect, basket, runner
from experiments.poi_reversal_cost.contact import exit_contact


def tape(mid):
    t=np.arange(len(mid),dtype=np.int64)*NS
    px=np.rint(np.asarray(mid)*10).astype(np.int32)
    return t,t,px-1,px+1,np.zeros(len(px),np.int32)


def test_confirmed_peak_is_asof_and_band_touch_ends_search():
    z=np.array([2.,4.,5.,4.,3.,2.,.5,10.])
    t=np.arange(len(z),dtype=np.int64)*NS
    def scan(z,t):
        return detect(t,z,np.zeros(len(t),np.int32),0,len(t),0,4.)
    a=scan(z,t)
    assert a[0][0]==1 and a[0][2]==4 and a[1][2]==5
    b=scan(z[:5],t[:5])
    np.testing.assert_array_equal(a[0][:3],b[0][:3])
    assert scan(np.array([2.,4.,.4,5.,3.]),t[:5])[0][2]==-1


@pytest.mark.parametrize("direction",[1,-1])
def test_adds_pay_spread_and_settle_at_common_exit(direction):
    data=tape(100+direction*np.array([0.,1.5,2.5,3.,1.,.5,0.,0.]))
    px=100+.1*direction
    legs,cash=basket(data,0,3*NS,3*NS+100_000_000,direction,px,103.0 if direction==1 else 97.,1)
    assert legs==3
    assert cash==pytest.approx((3-.1)+2*(3-1.6)+4*(3-2.6))
    assert basket(data,0,NS,NS+100_000_000,direction,px,px,1)[0]==1


def test_trail_arms_only_when_liquidation_quote_reaches_zone():
    data=tape([100,101,102,103,104,105,104,103,102,101])
    result=runner(data,0,1,8*NS,97.,103.,2.)
    assert result[2]==7*NS and result[4]==pytest.approx(102.9)


def test_stall_and_restart_are_confirmed_at_separate_publications():
    t=np.array([0,1,2,31,32,33,34],np.int64)*NS
    z=np.array([4.,5.,4.,4.2,4.3,3.25,.5])
    rows=detect(t,z,np.zeros(len(t),np.int32),0,len(t),0,4.)[0]
    assert rows[3]==4 and rows[4]==5
    seg=np.array([0,0,0,1,1,1,1],np.int32)
    assert detect(t,z,seg,0,len(t),0,4.)[0][3]==-1


def test_runner_and_multi_entry_keep_unknown_across_a_gap():
    raw,t,b,a,seg=tape([102,101,100,102,103])
    seg[2:]=1
    v=runner((raw,t,b,a,seg),0,1,3*NS,96.,107.,2.)
    assert v[-1]==-1 and np.isnan(v[4])
    assert np.isnan(basket((raw,t,b,a,seg),0,v[2],v[3],1,v[1],v[4],-1)[1])


def test_midpoint_contact_can_settle_before_bid_reaches_target():
    data=tape([98.,99.5,97.,96.,95.])
    pnl,end,status=exit_contact(data,0,3*NS,1,100.,np.inf)
    assert (end,status)==(NS+100_000_000,1)
    assert pnl==pytest.approx(1.3)


def test_jump_through_band_is_not_literal_contact():
    data=tape([98.,101.,102.,103.,104.])
    pnl,end,status=exit_contact(data,0,3*NS,1,100.,np.inf)
    assert (end,status)==(3*NS+100_000_000,0)
    assert pnl==pytest.approx(4.8)
