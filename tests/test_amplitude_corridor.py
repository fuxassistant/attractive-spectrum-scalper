import numpy as np
from experiments.amplitude_trailing_v1 import corridor_data as cd, corridor_state as st


def test_level_life_tracks_known_trend_without_refitting_late_prices():
    t=np.arange(361)
    mid=4000+np.sin(2*np.pi*t/45)
    slope=.006
    lo,hi,life=st.features(mid,.1,True)
    lo2,hi2,drift=st.features(mid+slope*t,.1,True)
    assert abs((hi2-lo2)-(hi-lo)) < .11
    assert drift[1]>life[1]+.45
    assert life[5]>=2 and abs(drift[5]-life[5])<=1
    poisoned=mid.copy();poisoned[180:]+=7
    lower,upper,other=st.features(poisoned,.1,True)
    assert (lower,upper)==(lo,hi) and other[11]>life[11]


def test_oco_uses_earliest_fill_even_when_other_side_is_more_profitable():
    mid=np.array([101.,100.9,100.1,100.3,102.,99.8,100.4])
    ts=np.array([0,1,3,4,5,6,7],np.int64)*cd.NS
    tactics=np.array([[.1,0,.50,.10,180,-1,0,0,0]])
    # Add a continuously observed tail for the post-fill limit.
    ts=np.r_[ts,np.arange(8,200,dtype=np.int64)*cd.NS]
    mid=np.r_[mid,np.repeat(100.4,192)]
    results=cd.play(ts,mid-.05,mid+.05,0,101.,100.,102.,100000000,.30,tactics)[0]
    near,far,oco=results
    assert near[5]==1 and far[5]==-1 and near[7]<far[7]
    np.testing.assert_allclose(oco,near,equal_nan=True)
