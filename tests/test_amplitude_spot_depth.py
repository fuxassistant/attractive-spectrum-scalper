import numpy as np
from experiments.amplitude_trailing_v1.spot_depth_tape import NS, VisibleBook
from experiments.amplitude_trailing_v1.spot_depth_legacy import packets
from experiments.amplitude_trailing_v1.spot_depth_game import bracket, design, play, to_tick
from experiments.amplitude_trailing_v1.spot_depth_size import avg_price


def test_display_requires_positive_visible_size_and_uses_packet_state():
    book=VisibleBook()
    book.apply([dict(id=1,bid=102,ask=0,size=0),dict(id=2,bid=100,ask=0,size=6),
                dict(id=3,bid=0,ask=105,size=7)],[])
    assert book.top()==(100,105,6,7)
    book.apply([dict(id=2,bid=101,ask=0,size=3),dict(id=4,bid=101,ask=0,size=2)],[2])
    assert book.top()==(101,105,5,7)
    book.apply([], [2,4])
    assert book.top()==(0,0,0,0)


def test_ephemeral_quote_and_stale_after_gap():
    stamp=np.array([0,0,0,0, NS,NS, 8*NS,8*NS],dtype=np.int64)
    ids=np.array([1,2,3,4,5,5,1,6])
    bids=np.array([100,99,0,0,104,104,100,98]);asks=np.array([0,0,103,105,0,0,0,0])
    delete=np.array([0,0,0,0,0,1,1,0],bool)
    out,orphan,_,_=packets(stamp,ids,bids,asks,np.where(delete,-10,10),delete)
    assert orphan==0
    assert (out[0,1:3]==[100,103]).all()
    assert (out[1,1:3]==[100,103]).all()
    assert out[2,5]==-1


def test_market_exit_uses_opposite_quote_and_real_latency():
    t=np.arange(0,20*NS,NS//10,dtype=np.int64)
    mid=np.ones(len(t))*100
    mid[5:10]=99.;mid[10:]=101.5
    b=mid-.10;a=mid+.10
    p=np.array([1.,99.5,0.,101.,98.,9.,0.,0.])
    z=play(t,b,a,0,p,0.,0.,.5,.2,NS//10)
    assert z[0]==1 and z[11]==3
    assert np.isclose(z[3],(101.4-99.1)-.2)
    assert z[9]==t[6] and z[10]==t[11]
    z2=play(t[:8],b[:8],a[:8],0,p,0.,0.,.5,.2,NS//10)
    assert z2[0]==2


def test_packet_size_is_in_hundredths_and_partial_depth_is_unknown():
    levels={10000000:100,10100000:200}
    assert avg_price(levels,1,True)==100.
    assert avg_price(levels,2,True)==100.5
    assert avg_price(levels,2,False)==101.
    assert np.isnan(avg_price(levels,4,True))


def test_quote_window_features_are_prefix_invariant():
    import pandas as pd
    day="2026-01-08";zero=pd.Timestamp(day,tz="UTC").value
    t=zero+np.arange(0,2400,dtype=np.int64)*NS
    m=4000+np.sin(np.arange(len(t))*.06)
    b=m-.10;a=m+.10;size=np.full(len(t),10);seg=np.ones(len(t),dtype=np.int64)
    first=design((t,b,a,size,size,seg),day)
    end=np.searchsorted(t,first["stamps"][1],side="right")
    altered=design((t,b+np.where(np.arange(len(t))>=end,350,0),a+np.where(np.arange(len(t))>=end,350,0),size,size,seg),day)
    assert np.allclose(first["x"][:2],altered["x"][:2],equal_nan=True)
    assert np.isclose(to_tick(4310.125),4310.12)
    assert bracket(99.,101.,1,0,0)[3]==100.
