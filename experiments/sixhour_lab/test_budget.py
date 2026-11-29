import numpy as np
from .day_budget import simulate
from experiments.landmark_level_routes.paths import NS


def test_daily_stop_flattens_after_latency_and_cancels_next_signal():
    t=np.arange(0,5*NS,NS//10,dtype=np.int64)
    bid=np.full(len(t),1000,dtype=np.int64)
    bid[t>=NS]=980
    bid[t>=NS+NS//10]=975
    data=(t,t,bid,bid+2,np.ones(len(t),dtype=np.int64))
    x=simulate(data,np.array([0,2*NS]),np.array([1,1]),np.array([105.,105.]),
        np.array([2*NS,4*NS]),2.,False,np.inf)
    assert np.isclose(x[0],-2.7)
    assert x[1]==1 and x[5] and np.isclose(x[6],.7)


def test_contact_in_entry_transit_still_records_the_arrival_spread():
    t=np.array([0,40_000_000,80_000_000,150_000_000,300_000_000,NS])
    bid=np.array([992,1004,1000,1012,1012,1012])
    ask=np.array([994,1016,1012,1014,1014,1014])
    data=(t,t,bid,ask,np.ones(len(t),dtype=np.int64))
    x=simulate(data,np.array([0]),np.array([1]),np.array([101.]),
        np.array([NS]),.8,False,np.inf)
    assert x[5] and np.isclose(x[4],-1.2) and np.isclose(x[0],0.)
