import numpy as np

from experiments.amplitude_trailing_v1.spot_oracle import run_lengths,states
from experiments.amplitude_trailing_v1.spot_choice_attribution import attribution


def test_unknown_is_independent_of_possible_ohlc_order():
    x=np.ones((2,3,2,16))*2
    y=np.full((2,6,18,12),np.nan);y[...,0]=0;y[...,1]=0;y[...,8:10]=0
    y[0,0,0,[0,1,2,3,4,8,9,10,11]]=[1,2,.2,.3,1,-.5,2,.1,.6]
    y[0,1,0,[0,1,8,9]]=[2,np.nan,np.nan,np.nan]
    y[1,0,0,[0,1,2,3,4,8,9,10,11]]=[1,1,.1,.3,1,1,1,.2,.3]
    _,_,_,_,_,a=states(x,y,.5)
    assert a["favorable"][0,0,0]
    assert not a["standing_favorable_lower"][0,0,0] and a["standing_favorable_upper"][0,0,0]
    assert a["close_missing"][0,1,0] and a["standing_missing"][0,1,0]
    assert a["standing_favorable_lower"][1,0,0] and not a["standing_ambiguous"][1,0,0]


def test_runs_break_across_missing_decisions_and_midnight():
    m=np.array([15,21,27,33,39,45,51,1440+15]);active=np.ones(len(m),bool)
    good=np.array([1,0,1,0,0,0,1,1],bool)
    spans=run_lengths(m,active,~active,good)
    assert spans.anchors.tolist()==[2,1,1]
    assert spans.minutes_between_first_and_last.tolist()==[12,0,0]


def test_menu_attribution_identifies_known_pure_role_and_wait_effects():
    plans=np.arange(108)
    # The first synthetic decision benefits solely from choosing far over near.
    # At the second all alternatives lose identically, so only WAIT adds value.
    net=np.stack([(plans%3==1).astype(float)*2,-np.ones(108)])
    coalition,v=attribution(net,(1,0,1,0))
    assert coalition[0]==-1 and coalition[31]==2
    assert np.isclose(v["role"],2) and np.isclose(v["wait"],1)
    assert all(abs(v[name])<1e-9 for name in ("scale","tilt","tactic"))
