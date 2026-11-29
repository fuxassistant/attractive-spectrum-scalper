import numpy as np
import pytest

from experiments.poi_contact_decision.data import LATENCY, NS, scan, state_features


def book(seconds, bids, asks=None):
    t = np.rint(np.array(seconds) * NS).astype(np.int64)
    b = np.rint(np.array(bids) * NS).astype(np.int64)
    a = b + NS if asks is None else np.rint(np.array(asks) * NS).astype(np.int64)
    return t,b,a


@pytest.mark.parametrize("side", [1,-1])
def test_contact_then_mandatory_trigger_during_close_latency(side):
    t,b,a = book([0,1,1.05,1.1,1.15,2], [100,102,112,111,110,109])
    if side == -1:
        b,a = 220*NS-a,220*NS-b
    level = (102 if side==1 else 118)*NS
    status,j,tr,why,hold_fill,hold_cash,close_fill,close_cash = scan(t,b,a,0,side,level)
    assert (status,j,tr,why) == (0,1,t[2],1)
    assert (hold_fill,hold_cash) == (t[4],9.)
    assert (close_fill,close_cash) == (t[3],10.)


def test_same_publication_barrier_precedes_contact():
    t,b,a = book([0,1,1.1,2],[100,110,109,108])
    assert scan(t,b,a,0,1,103*NS)[:4] == (3,-1,t[1],1)


def test_target_already_crossed_at_entry_prevents_decision():
    t,b,a = book([0,1,2,3],[100,102,100,103])
    assert scan(t,b,a,t[1],1,102*NS)[:2] == (2,-1)


def test_timer_is_wall_clock_at_deadline_and_marks_book_asof_latency():
    t,b,a = book([0,899,900.08,900.2],[100,100,102,103])
    s,j,tr,why,fill,cash,_,_ = scan(t,b,a,0,1,110*NS)
    assert (s,j,tr,why,fill,cash)==(3,-1,900*NS,0,900*NS+LATENCY,1.)


def test_first_contact_exact_deadline_already_preempted():
    t,b,a = book([0,899,900,901],[100,100,102,102])
    assert scan(t,b,a,0,1,102*NS)[:4] == (3,-1,t[2],0)


def test_exact_barrier_at_deadline_keeps_original_barrier_reason():
    t,b,a = book([0,899,900,901],[100,100,109,108])
    assert scan(t,b,a,0,1,102*NS)[:4] == (3,-1,t[2],1)


def test_censored_close_and_hold_keep_the_decision():
    t,b,a=book([0,1,1.02],[100,102,102])
    s,j,tr,why,fill,cash,close,early = scan(t,b,a,0,1,102*NS)
    assert (s,j,tr,fill,close)==(0,1,-1,-1,-1)
    assert np.isnan(cash) and np.isnan(early)


def test_censored_before_entry_never_invents_fill():
    t,b,a=book([0,.08],[100,101])
    assert scan(t,b,a,LATENCY,1,102*NS)[:5]==(5,-1,-1,-1,-1)


def test_prefix_transform_unchanged_after_future_bbo_removed():
    t,b,a=book([0,.5,1,1.2,2],[100,99,102,101,103])
    status,j,*_=scan(t,b,a,0,1,102*NS)
    assert status==0 and j==2
    cut=j+1
    values=state_features(t,b,a,0,1,j)
    np.testing.assert_array_equal(values,state_features(t[:cut],b[:cut],a[:cut],0,1,j))
    assert values[0]==1 and values[1]==1 and values[3]==1 and values[4]==2
