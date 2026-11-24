import numpy as np

from experiments.amplitude_trailing_v1.spot_signal import first_gate
from experiments.amplitude_trailing_v1.spot_signal_learn import select


def tape():
    cl=np.tile([99.0,101.0],40)
    bars=np.column_stack([cl,cl+.15,cl-.15,cl,np.ones(len(cl))*10])
    bars[51]=[100.,100.1,99.9,100.,10.]
    bars[52]=[100.,103.,97.,100.,22.]
    return bars


def test_next_open_and_later_bars_cannot_change_observed_first_signal():
    a=tape();b=a.copy();b[53:,:]=np.nan
    g0,s0,y0=first_gate(a,np.array([52]));g1,s1,y1=first_gate(b,np.array([52]))
    assert g0.tolist()==[1] and g1.tolist()==[1]
    assert np.array_equal(s0,s1) and np.allclose(y0,y1,equal_nan=True)
    # Both fixed-direction options signaled at the same close; OCO abstains within the minute.
    assert set(s0[0,:2])=={-1,1} and s0[0,2]==0


def test_missing_observation_is_not_an_observed_nontrigger():
    b=tape();b[52]=np.nan
    g,s,_=first_gate(b,np.array([52]))
    assert g.tolist()==[-1] and not s.any()


def test_one_live_option_per_origin_or_wait():
    row=select(4,np.array([1,1,2]),np.array([.2,.4,-.5]),0.)
    assert row.tolist()==[-1,1,-1,-1]
