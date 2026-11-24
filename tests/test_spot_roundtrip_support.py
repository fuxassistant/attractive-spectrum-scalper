import numpy as np

from experiments.amplitude_trailing_v1.spot_roundtrip_support import prefixes,rotations


def count(sequence,reset=False,middle=False):
    return rotations(np.array(sequence,dtype=float),reset,middle)


def test_same_wall_bounces_do_not_complete_a_range_and_opposite_start_is_directional():
    assert count([.5,.1,.5,.1,.5,.1])[:3]==(0,3,0)
    assert count([.5,.9,.5,.1,.5,.9])[0]==0
    assert count([.5,.9,.5,.1,.5,.9,.5,.1])[0]==1
    assert count([.5,.1,.5,.9,.5,.1,.5,.9,.5,.1])[0]==2


def test_a_breach_starts_a_new_life_and_middle_observation_can_be_required():
    history=[.5,.1,.9,.1,.9,.1]
    assert count(history,True)[0]==2
    assert count(history,True,True)[0]==0
    assert count(history+[1.3],True)[0]==0
    assert count(history+[1.3,.5,.1,.5,.9,.5,.1],True,True)[0]==1


def test_formation_and_excluded_trigger_candle_do_not_count_as_a_rotation():
    close=np.tile([100.,102.],40)
    bars=np.c_[close,close+.01,close-.01,close,np.ones(len(close))]
    args=(np.array([50]),np.array([2]),np.array([24]),np.array([False]),np.array([1]))
    a=prefixes(bars,*args)
    modified=bars.copy();modified[51:,3]=1100.
    b=prefixes(modified,*args)
    assert np.array_equal(a[:,5:15],b[:,5:15])
    assert a[0,3]!=b[0,3]
