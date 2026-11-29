from types import SimpleNamespace
import numpy as np

from .fifo_first_fill import observe, LAT
from .fifo_price_review import crossing


def example(exit_time, status=2):
    t=np.arange(100)*LAT
    b=np.full(len(t),1000)
    a=np.full(len(t),1002)
    data=(t,t,b,a,np.zeros(len(t),dtype=int))
    row=SimpleNamespace(entry=20*LAT,side=1,status=status,expiry=70*LAT,
                        exit=exit_time,pnlX=6.,endX=exit_time,opening=99.9,signal=10*LAT)
    return observe(data,row)


def test_limit_fills_while_its_cancel_is_in_flight():
    result=example(21*LAT+LAT//2)
    assert result["active"] and result["reason"]=="crossed_cancel" and result["close_cash"]==6.


def test_sell_after_cancel_ack_uses_the_bid():
    result=example(35*LAT)
    assert result["reason"]=="cancel_then_market" and result["close_end"]==23*LAT
    assert np.isclose(result["close_cash"],.1)
    assert example(22*LAT)["reason"]=="simultaneous_cancel"


def test_first_price_step_begins_at_the_fill_receipt_and_ends_before_cancellation():
    t=np.arange(6,dtype=np.int64)*LAT
    b=np.array([800,1000,1003,1010,1030,1035])
    a=b+2
    seg=np.zeros(len(t),dtype=np.int64)
    assert crossing(t,t,b,a,seg,LAT,5*LAT,1)==3*LAT
    assert crossing(t,t,b,a,seg,LAT,3*LAT,1)==0
    seg[2:]=1
    assert crossing(t,t,b,a,seg,LAT,5*LAT,1)==-1
