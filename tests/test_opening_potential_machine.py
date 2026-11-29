import json

import numpy as np
import pandas as pd
import pytest

from experiments.mechanical_lab.data import digest
from experiments.opening_potential_v1.machine import OpeningPotentialMachine,ACTIONS


def saved_machine(tmp_path):
    model=dict(transform=dict(columns=['x_test'],median=[0],mean=[0],std=[1]),
        mean_clean=[0,0,.3],mean_economic=[0,0,.2],path_theta=np.zeros((3,7)).tolist(),
        retention_theta=np.zeros((3,5)).tolist())
    (tmp_path/'models.json').write_text(json.dumps({'sequence':{a:model for a in ACTIONS}}))
    (tmp_path/'manifest.json').write_text(json.dumps({'artifacts':{'models.json':digest(tmp_path/'models.json')}}))
    (tmp_path/'protocol.json').write_text(json.dumps({'config':{'policy':{'minimum_predicted_economic_R':.05}}}))
    return OpeningPotentialMachine(tmp_path)


def test_runtime_uses_only_feature_snapshot_and_honors_quote_support(tmp_path):
    machine=saved_machine(tmp_path)
    x=pd.DataFrame(dict(origin_id=['one'],t_ns=[1000000000],side=[1],amplitude=[2.],
                        x_test=[0.],x_place_profile_current_quote_known=[1.]))
    original=machine.assess(x)
    x['future_reward']=1e12
    assert machine.assess(x)==original
    assert original[0]['selected_action']=='continuation_1r'
    x['x_place_profile_current_quote_known']=0.
    assert machine.assess(x)[0]['selected_action']=='WAIT'


def test_runtime_rejects_mutated_model_bytes(tmp_path):
    saved_machine(tmp_path)
    with (tmp_path/'models.json').open('a') as f:f.write(' ')
    with pytest.raises(ValueError,match='identity'):
        OpeningPotentialMachine(tmp_path)


def test_runtime_rejects_float_nanosecond_clock(tmp_path):
    machine=saved_machine(tmp_path)
    f=pd.DataFrame(dict(origin_id=['one'],t_ns=[1e18],side=[1],amplitude=[2.],
        x_test=[0.],x_place_profile_current_quote_known=[1.]))
    with pytest.raises(TypeError,match='Integer'):
        machine.assess(f)
