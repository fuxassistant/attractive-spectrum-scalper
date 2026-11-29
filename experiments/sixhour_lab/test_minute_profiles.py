import numpy as np
from .minute_profiles import outcome,make_tokens


def test_bar_order_is_an_interval_and_missing_future_is_unknown():
    t=np.array([2,3,5],dtype=np.int64)
    x=np.array([[100,101,99,100,2],[100,103,97,101,1],[99,99,99,99,1]],dtype=float)
    assert outcome(t,x,0,6,1,102.,2.)==(4,-2.,2.,4)
    assert outcome(t,x,0,6,-1,98.,2.)==(4,-2.,2.,4)
    assert outcome(t,x,0,6,1,104.,4.)[0]==0


def test_expired_idea_and_gap_past_stop():
    t=np.array([2,3],dtype=np.int64)
    x=np.array([[100,101,99,100,2],[96,98,95,97,1]],dtype=float)
    assert outcome(t,x,0,4,1,101.5,2.)==(2,-4.,-4.,3)
    assert outcome(t,x,0,4,-1,101.,2.)==(5,0.,0.,2)


def test_tokens_consumed_no_future_bar():
    x=np.tile(np.array([[100.,101.,99.,100.,1.]]),(122,1))
    z=make_tokens(x,120,102.,1,2.,.5)
    x[120:]=500.
    np.testing.assert_equal(z,make_tokens(x,120,102.,1,2.,.5))
