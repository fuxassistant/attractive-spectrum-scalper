import numpy as np
from experiments.amplitude_trailing_v1 import entry_timing
from experiments.amplitude_trailing_v1.protection_frontier import utilities


def test_duration_risk_preferences_compare_outcomes_on_the_same_entry():
    result=np.array([[.50,.20,.80],[.30,.20,.10]])
    assert utilities(result,0.,0.).argmax()==0
    assert utilities(result,.50,0.).argmax()==1


def test_launch_wait_and_stop_are_decided_without_future_dates(monkeypatch):
    outcomes=[[-.1],[.4],[2.5],[3.0],[4.0]]
    monkeypatch.setattr(entry_timing,"immediate",lambda m,d,ids,g,s:np.tile(outcomes[g],(len(ids),1)))
    monkeypatch.setattr(entry_timing,"features",lambda d,ids,g,rep:np.full((len(ids),1),g))
    actor=dict(model=None,spec={"rep":"life"},continuation={0:.20,1:.25,2:0.,3:0.,4:0.})
    stage,arm=entry_timing.policy(actor,{},np.arange(2),0.,"free")
    assert stage.tolist()==[1,1] and arm.tolist()==[0,0]
    actor["continuation"][0]=-.01
    stage,arm=entry_timing.policy(actor,{},np.arange(2),0.,"free")
    assert stage.tolist()==[-1,-1] and arm.tolist()==[-1,-1]
    stage,arm=entry_timing.policy(actor,{},np.arange(2),0.,"forced_origin")
    assert stage.tolist()==[0,0] and arm.tolist()==[0,0]
