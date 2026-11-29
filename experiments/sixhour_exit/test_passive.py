import numpy as np
import pytest
from experiments.sixhour_exit.passive import first_contact,exit_after_fill,pilot_dates,LAT,NS
from experiments.sixhour_exit.test_exit import tape


def test_touch_requests_cancel_inside_order_latency_without_fabricating_fill():
    t=np.array([0,50_000_000,100_000_000,150_000_000,240_000_000,350_000_000,NS],np.int64)
    px=np.array([101.,103.,101.,100.,99.,99.2,100.]);v=np.rint(px*10).astype(np.int32)
    data=(t,t,v-1,v+1,np.zeros(len(v),np.int32));touch=first_contact(data,0,NS,103.)
    assert touch==50_000_000
    cash,end,reason=exit_after_fill(data,150_000_000,100.5,1,103.,NS,True)
    assert end==250_000_000 and reason==3 and cash==pytest.approx(-1.6)


@pytest.mark.parametrize('side',[1,-1])
def test_passive_fill_has_own_stop_and_exit_side(side):
    data=tape(100+side*np.array([0,-1,-2,-5,-6,-7,-8.]))
    cash,end,reason=exit_after_fill(data,NS,100-side*1,side,100+side*3,5*NS,False)
    assert (end,reason)==(3*NS+LAT,2) and cash==pytest.approx(-4.1)


def test_loss_of_feed_with_open_passive_position_is_unknown():
    d=tape([100.,100.,100.,100.1,100.2,100.3]);d[4][2:]=1
    cash,end,why=exit_after_fill(d,NS,100.,1,103.,4*NS,False)
    assert np.isnan(cash) and end==-1 and why==-1
