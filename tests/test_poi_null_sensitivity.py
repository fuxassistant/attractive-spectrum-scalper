import numpy as np
from experiments.poi_null_audit_v1.sensitivity import rebuilt_prefix,future_tapes
from experiments.poi_null_audit_v1.study import read,HERE
from experiments.poi_null_audit_v1.race import races


def test_synthetic_contact_is_rebuilt_from_completed_past():
    cfg=read(HERE/'config.json');q,obs=rebuilt_prefix(17,cfg)
    assert obs['origin_index']==len(q)-1 and obs['prior_visits']>=3
    # A quote can jump directly from the outer area into the contact band.
    assert obs['previous_departure_ns']<obs['approach_start_ns']<=obs['t_ns']
    assert obs['poi_available_ns']<obs['t_ns']


def test_generated_tape_has_separate_epochs_exact_costs_and_native_targets():
    q,obs=rebuilt_prefix(0,read(HERE/'config.json'))
    u=np.r_[np.zeros((1,121)),np.ones((1,121))]
    future,origins,p=future_tapes(u,np.array([1,-1]),.3,1,q)
    assert future.epoch.iloc[origins[0]]!=future.epoch.iloc[origins[1]]
    assert np.all(future.ask_nano-future.bid_nano==200_000_000)
    y=races(future,origins,distance_ticks=20,horizon_seconds=120)
    assert y['label'].tolist()==[1,2]
    assert ((p[:,121]-p[:,1])/1e9).tolist()==[12,-12]
    assert np.all(p[:,0]==q.bid_nano.iloc[-1])
