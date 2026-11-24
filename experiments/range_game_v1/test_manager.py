import numpy as np
from experiments.range_game_v1.manager import fit_manager,replay


def _slot():
    return dict(episode_id=42,touch=np.zeros(120,dtype=int),x=np.zeros((120,3),np.float32),
                opens=np.full(121,101.),signal_close=np.full(120,101.),lower=np.full(120,100.),
                upper=np.full(120,102.),valid=np.ones(120,bool))


def test_chronology_and_cost():
    s=_slot()
    s["touch"][[0,2,3]]=[1,-1,1]
    s["opens"][:4]=[100.,100.7,101.8,100.2]
    s["signal_close"][1:4]=[100.6,101.7,100.1]
    hard=replay(s,0,None,"hard")
    assert hard["n"]==1 and hard["trades"][0]["reason"]=="target"
    np.testing.assert_allclose(hard["net"],1.3)
    flips=replay(s,0,None,"mechanical")
    assert flips["reverse"]==2 and flips["n"]==3
    assert [(t["entry"],t["exit"]) for t in flips["trades"]]==[(0,2),(2,3),(3,12)]
    assert all(a["exit_price"]==b["entry_price"] for a,b in zip(flips["trades"],flips["trades"][1:]))
    np.testing.assert_allclose(flips["net"],flips["gross"]-1.5)
    s["opens"][3]=np.nan
    assert replay(s,0,None,"mechanical")["unknown"]==1


def test_management_row_ignores_contemporaneous_fill():
    s=_slot()
    s["touch"][:60:3]=1
    s["touch"][1:60:3]=-1
    m=fit_manager([s]*5,[0,2])
    a=replay(s,0,m)
    s["opens"][1]=110.
    b=replay(s,0,m)
    assert a["actions"][1]==b["actions"][1]
    assert replay(s,-1,m)["n"]==0

