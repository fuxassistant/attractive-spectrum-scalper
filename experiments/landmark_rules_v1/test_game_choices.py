import numpy as np
from .reaction import starts
from .spot import play
from .mobility import mark

def test_inward_response_and_roundtrip_are_observed_before_orders():
    mid=np.array([.1,.29,.81,.69,.10,.31,.5,.5])
    valid=np.ones(len(mid),bool)
    a=starts(mid,valid,0.,1.)
    assert a["first_wall"]==(0,1)
    assert a["bounce"]==(1,1)
    assert a["bounce_after_cross"]==(3,-1)
    assert a["bounce_after_roundtrip"]==(5,1)
    valid[3]=False
    b=starts(mid,valid,0.,1.)
    assert "bounce_after_cross" not in b
    assert "bounce_after_roundtrip" not in b

def test_spot_timeout_on_last_open_needs_no_next_close():
    c=np.full(12,5.)
    c[3:]=1.
    o=np.ones(13)
    o[12]=1.8
    net,filled=play(o,c,0.,10.,0)
    assert filled==1 and np.isclose(net,.30)

def test_missing_quotes_do_not_imply_no_excursion():
    mid=np.array([1.,1.,1.,1.])
    labels=mark(mid,mid,np.array([True,True,False,True]),1,1.,.5,1.5,.3)
    assert np.isnan(labels).all()
