import numpy as np
import pytest

from experiments.amplitude_trailing_v1.spot_streak import replay
from experiments.amplitude_trailing_v1.spot_signal_sensitivity import signs,synth


def state(cash):
    t=np.arange(len(cash),dtype="int64")*12+15
    return t,np.zeros(len(t),int),np.ones(len(t),int),np.ones(len(t),int),t+4,np.asarray(cash,float)


def test_own_loss_streak_skips_exact_matching_next_opportunities():
    args=state([-1,-1,2,3,-1,-1,7])
    take,_,used=replay(*args,False,True,2)
    assert take.tolist()==[True,True,False,False,True,True,False]
    assert np.all(used[1:]<args[0][1:])
    adjusted=state([-1,2,2,3,-1,-1,7])
    other,_,_=replay(*adjusted,False,True,2)
    assert np.array_equal(take[:2],other[:2]) and other[2]


def test_outcome_must_mature_before_it_changes_state():
    args=list(state([-1,-1,1]));args[4][0]=args[0][1]+1
    with pytest.raises(ValueError,match="maturity"):replay(*args,False,True,2)


def test_shadow_can_track_skipped_losses_while_own_memory_cannot():
    args=state([-1,-1,-1,-1,-1,-1,-1,-1])
    own,_,_=replay(*args,False,True,2);shadow,_,_=replay(*args,True,True,2)
    assert own[4] and not shadow[4]


def test_planted_expected_premium_and_shared_origin_noise():
    m=np.array([180,180,200,240]);assert signs(m,41)[0]==signs(m,41)[1]
    raw=np.array([4.,-2.]);treat=np.array([True,False])
    expected=(synth(raw,1.,treat,.3)+synth(raw,-1.,treat,.3))/2-.5
    assert np.allclose(expected,[.3,-.5])
