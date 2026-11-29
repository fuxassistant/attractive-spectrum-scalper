import numpy as np
from experiments.amplitude_trailing_v1 import inposition_graph as g


def test_controller_amends_only_on_arrival_and_close_orders_use_actual_mark():
    t=np.array([0,5,5.05,5.1,6,6.1,10])*g.NS
    t=t.astype(np.int64)
    p=np.array([-2,12,11,10,6,-2,15],np.int32)
    start=np.array([5*g.NS,1,-10,12,-2,2],float)
    code,nxt,term=g.advance(t,p,10*g.NS,start,g.TIGHT,10.,50.)
    assert code==-1 and term[0]==-.5 and term[-1]==8
    code,nxt,closed=g.advance(t,p,10*g.NS,start,g.CLOSE,10.,50.)
    assert code==-1 and closed[0]==.7 and closed[3]==5.1


def test_unfilled_amendment_and_no_future_data():
    t=np.array([0,5,5.09,5.1,10])*g.NS;t=t.astype(np.int64)
    p=np.array([-2,12,7,6,7],np.int32)
    start=np.array([5*g.NS,1,-10,12,-2,2],float)
    code,nxt,_=g.advance(t,p,10*g.NS,start,g.TIGHT,10.,50.)
    assert code==0 and nxt[2]==-10
    code,_,_=g.advance(t,p,int(5.05*g.NS),start,g.CLOSE,10.,50.)
    assert code==-2
    n,a=g.proposals(7,8,12.,10.,3.)
    assert not a[g.BE] and not a[g.TIGHT] and a[g.CLOSE]
