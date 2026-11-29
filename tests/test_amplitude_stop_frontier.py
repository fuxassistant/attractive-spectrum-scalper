import json

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.build import HERE
from experiments.amplitude_trailing_v1.stop_frontier import daystats,oracle,policy_actions


def config():
    return json.loads((HERE/"stop_frontier_protocol.json").read_text())


def test_chosen_arm_requires_its_own_risk_and_change_support():
    cfg=config()
    x=pd.DataFrame({"risk_unit":[1.,1.]})
    val=np.zeros((2,7,4));val[:,:,3]=.5
    val[:,0,:3]=[.8,.2,.55];val[:,1,:3]=[.4,.16,.1]
    val[1,:,3]=.19
    a=policy_actions(x,{"m":val},cfg)
    assert a["m/cash@0.02"].tolist()==[1,0]
    assert a["m/budget@0.02"].tolist()==[2,0]
    assert a["m/conservative@0.08"].tolist()==[2,0]


def test_oracle_obeys_budget_and_prefers_shorter_identical_cash_risk():
    cfg=config();names=cfg["actions"]
    x=pd.DataFrame(dict(risk_unit=[2.],entry_id=[1],date=["2026-04-01"],split=["evaluation"],canonical=[True]))
    net=np.array([[-1,-.8,-.8,1,-2,-2,-2,-2]])
    m=dict(net=net,mae=np.array([[1,1,1,2,3,3,3,3]]),hold_s=np.array([[2,11,8,20,30,30,30,30]]),
           giveback=np.ones((1,8)),known=np.array([True]))
    o,front=oracle(x,m,cfg)
    assert o[o.budget_R==0].action.iat[0]==names[2]
    assert o[o.budget_R==.5].action.iat[0]==names[3]
    assert "fast" not in front.nondominated.iat[0].split("|")
    assert front.any_favorable.iat[0] and not front.any_strict.iat[0]


def test_concentration_removes_actual_two_best_cash_days():
    v=daystats(pd.Series([-4.,1.,5.,6.]))
    assert v["sum_delta"]==8 and v["ex_best_one"]==2 and v["ex_best_two"]==-3
    assert np.isclose(v["top_two_share_positive"],11/12)
