import numpy as np
import pytest

from .delayed_entry import NS, search


def book(moves,side=1,times=None):
    t=np.asarray(times if times is not None else range(len(moves)),dtype=np.int64)*NS
    mid=1000+side*np.array(moves)
    return t,t,mid-1,mid+1,np.ones(len(t),dtype=np.int32)


@pytest.mark.parametrize("side",[-1,1])
def test_grid_wait_and_reversal_are_different_and_mirror(side):
    data=book([0,-10,-20,-12,-10,1,15,15],side)
    args=(*data,0,7*NS,side,2000+side*30,20)
    assert search(*args,0,False)==(NS,0)
    assert search(*args,1,False)==(4*NS,0)
    assert search(*args,1,True)==(-1,2)


def test_return_before_entry_is_a_skip_even_at_confirmation():
    data=book([0,-10,17,20])
    assert search(*data,0,3*NS,1,2030,20,1,False)==(-1,1)


def test_timer_can_fire_between_quotes():
    data=book([0,-1,-2,-3,-4],times=[0,12,24,31,42])
    assert search(*data,0,42*NS,1,2030,20,2,False)==(30*NS,0)
