import numpy as np
from .checks import _leg, marks, SECOND


def test_bid_ask_exit_uses_next_quote_and_pays_both_sides():
    d=dict(t_ns=np.arange(5)*SECOND,epoch=np.ones(5),quote_valid=np.ones(5,dtype=bool),
           bid=np.array([.9,.98,.99,1.51,1.42]),ask=np.array([1.1,1.12,1.09,1.71,1.62]))
    ix={t:i for i,t in enumerate(d["t_ns"])}
    r=_leg(d,ix,0,0,1,.5,2.5)
    assert r["reason"]=="target" and r["fill_offset"]==4
    assert np.isclose(r["entry"],1.12) and np.isclose(r["exit"],1.42) and np.isclose(r["net"],0.)
    assert np.isclose(marks(d,ix,0,0,1,1.5)["room"],0.)
    d["epoch"][4]=2
    assert np.isnan(_leg(d,ix,0,0,1,.5,2.5)["net"])


def test_short_crosses_bid_then_ask_and_retains_negative_gap():
    d=dict(epoch=np.ones(4),quote_valid=np.ones(4,dtype=bool),
           bid=np.array([1.,.9,1.5,1.9]),ask=np.array([1.1,1.,1.6,2.1]))
    ix={i*SECOND:i for i in range(4)}
    r=_leg(d,ix,0,0,-1,.4,1.4)
    assert r["reason"]=="stop" and np.isclose(r["net"],-1.5)
    d["quote_valid"][1]=False
    r=_leg(d,ix,0,0,-1,.4,1.4)
    assert np.isnan(r["net"]) and np.isnan(r["entry"])

