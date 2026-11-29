import numpy as np
import pandas as pd

from experiments.frozen_entry_filter.accounts import frozen_rule, occupy, day_controls, request_flags


def test_thresholds_use_published_signal_values():
    frame = pd.DataFrame(dict(scale=[5,5,5,5,2], x_spread=[.3,1.,1.01,.5,.5],
                              prior_seconds=[901,901,901,900,1900]))
    assert frozen_rule(frame).tolist() == [False,True,False,False,False]


def test_priority_exact_release_and_unknown_reservation():
    signal = np.array([0,0,10,10,18,20], dtype=np.int64)
    end = np.array([10,5,20,14,21,29], dtype=np.int64)
    np.testing.assert_array_equal(occupy(signal,end,np.ones(6,dtype=bool)), [1,0,1,0,0,1])


def test_archived_precision_changes_only_lower_boundary():
    d=pd.DataFrame(dict(scale=[5.]*4, x_spread=np.array([.2,.3,1.,1.1],dtype="float32"),prior_seconds=[901.]*4))
    assert request_flags(d,False).tolist()==[False,True,True,False]
    assert request_flags(d,True).tolist()==[False,False,True,False]


def test_conditioning_retains_requests_executions_and_unknown_entry():
    d = pd.DataFrame(dict(signal_ns=[0,1,2,3,4,5], book_until=[2,3,4,5,6,7],
                          entry_known=[True,False,True,True,False,True], hold_cash=[2.,np.nan,1.,-1.,np.nan,3.],
                          hour_utc=[9]*6, scale=[5]*6, family=['trend2']*6, side=[1]*6,session_bucket=['london']*6))
    chosen = np.array([False,True,True,False,True,False])
    for mode in ['requests','executed','causal']:
        ans,_,_ = day_controls(d,chosen, np.full(6,.5), mode, 64, np.random.default_rng(12))
        if mode!='causal':
            assert (ans[:,0]==3).all()
        if mode=='executed':
            assert (ans[:,1]==2).all() and (ans[:,2]==0).all()
