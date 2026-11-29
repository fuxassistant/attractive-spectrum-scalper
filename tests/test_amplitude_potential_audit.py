import numpy as np

from experiments.amplitude_trailing_v1.inposition_verify import exact_dp, proposed
from experiments.amplitude_trailing_v1.rotation_tick_census import half_even
from experiments.amplitude_trailing_v1.bracket_portability import brackets


def test_potential_conserves_terminal_utility_even_when_intermediate_ranks_flip_and_unknown_stays_excluded():
    edges=np.array([[1,-3,-2,-3,-1],[-1,-1,-3,-3,-1]],dtype='int32');mask=edges!=-3
    end=np.full((2,5,5),np.nan);end[0,4,0]=.8;end[1,0,0]=2.;end[1,1,0]=2.;end[1,4,0]=.1
    phi=np.array([-.4,1.2]);risk=np.array([1.,1.])
    n,error,changed=exact_dp(edges,end,mask,phi,risk)
    assert n==2 and error<1e-12 and changed==0
    nxt,valid=proposed(4,1,4,3.)
    assert valid[0] and valid[1] and not valid[2] and valid[4]


def test_integer_snap_is_invariant_to_equivalent_float_wall_construction():
    a=(4235.2+4235.4)/2
    b=4235.3
    assert np.array_equal(brackets(a,4237.6,-1,1,2)[1],brackets(b,4237.6,-1,1,2)[1])
    assert np.array_equal(half_even(np.array([3,5,7,9]),2),[2,2,4,4])
