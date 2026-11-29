import numpy as np
from experiments.poi_persistence.depth_series import reconstruct_four


def test_weighted_sweep_uses_multiple_levels_on_both_sides_and_tracks_cancel():
    tick=100_000_000
    acts=np.frombuffer(b"AAAAAAC",dtype=np.uint8)
    side=np.frombuffer(b"BBBAAAB",dtype=np.uint8)
    prices=np.array([1000,999,997,1003,1004,1007,999])*tick
    sizes=np.array([1,2,2,1,1,4,1])
    bid,ask=reconstruct_four(acts,side,prices,sizes,np.array([1,2,3,4,5,6,2]),np.array([5,6]),
           np.full(2,1000*tick),np.full(2,1003*tick),np.ones(2,int),np.ones(2,int))
    assert bid[0].tolist()==[1999*tick,2998*tick,3995*tick]
    assert bid[1].tolist()==[1999*tick,2996*tick,3993*tick]
    assert ask[1].tolist()==[2007*tick,3014*tick,4021*tick]
