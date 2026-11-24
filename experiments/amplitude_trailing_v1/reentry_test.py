"""Fixed-common-gate experiments must expose the same first trade to every arm."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.amplitude_trailing_v1.reentry_data import HERE, NS, attempt, duration, gate_admission, plan_for
from experiments.amplitude_trailing_v1.reentry_learn import matrix, select

CFG=json.loads((HERE/"reentry_protocol.json").read_text())


def test_horizon_assignment_is_preprice_balanced_and_nonoverlapping():
    first=[duration("2026-01-02",i,CFG) for i in range(99)]
    assert all(sorted(first[i:i+3])==[180,360,540] for i in range(0,99,3))
    assert first==[duration("2026-01-02",i,CFG) for i in range(99)]
    assert max(first)<CFG["grid_s"]


def test_touch_reclaim_exclusive_and_rearm_clock_uses_new_visit():
    t=np.arange(12,dtype=np.int64)*NS
    m=np.array([103,100,99,104,101,100,99,101,102,101,100,105],dtype=float)
    p=np.array([1,100,0,104,98,9,0,0],dtype=float)
    first=attempt((t,m,m),0,11*NS,8,p,100,.3,5)
    assert first["reason"]=="TARGET"
    gate=first["exit_ns"]+NS
    assert gate==4.1e9
    touch=attempt((t,m,m),gate,11*NS,8,p,100,.3,5)
    p[2]=1.
    reclaim=attempt((t,m,m),gate,11*NS,8,p,100,.3,5)
    assert touch["entry_ns"]==5.1e9 and reclaim["entry_ns"]==7.1e9
    assert touch["exit_ns"]==reclaim["exit_ns"]==11e9
    assert touch["net"]-reclaim["net"]==pytest.approx(1.)


def test_time_expiry_unknown_and_no_fill_are_separate():
    t=np.arange(12,dtype=np.int64)*NS
    m=np.full(12,102.)
    p=np.array([1,100,0,104,98,9,0,0],dtype=float)
    assert attempt((t,m,m),0,9*NS,2,p,100,.3,5)["net"]==0
    assert np.isnan(attempt((t[:3],m[:3],m[:3]),0,9*NS,4,p,100,.3,5)["net"])
    assert attempt((t,m,m),0,int(.1*NS),2,p,100,.3,5)["reason"]=="NO_HOLD_TIME"


def test_admission_time_available_and_epoch():
    d=SimpleNamespace(admission_ns=np.array([0,3,5])*NS,admission_epoch=np.array([1,1,2]),
                      admission_ok=np.array([True,False,True]))
    assert gate_admission(d,2*NS,1)=="READY"
    assert gate_admission(d,2*NS+1,1)=="GATE_ADMISSION_UNKNOWN"
    assert gate_admission(d,3*NS,1)=="GATE_ADMISSION_DISABLED"
    assert gate_admission(d,5*NS,1)=="GATE_ADMISSION_UNKNOWN"


def test_mirror_and_one_action_regardless_of_other_outcomes():
    long=plan_for(1,True,95,105,100,CFG)
    short=plan_for(-1,True,95,105,100,CFG)
    for col in (1,3,4):
        assert long[col]+short[col]==200
    assert long[2]==short[2]
    scores=np.array([[0.,.15,.05,.9,.4],[0.,-.3,-.4,-.1,-.2]])
    assert select(scores,"both_sides_exclusive",0.).tolist()==[3,0]
    assert select(scores,"same_only",0.).tolist()==[1,0]
    assert select(scores,"same_only",.15).tolist()==[0,0]


def test_unknown_action_rows_never_substitute_known_siblings():
    states=pd.DataFrame({"origin_ns":[3,1]})
    choices=pd.DataFrame({"origin_ns":[1,1,3,3],"action":["CANCEL","TOUCH"]*2,"net":[0,1,0,np.nan]})
    payoffs=matrix(states,choices,["CANCEL","TOUCH"],"net")
    assert np.isnan(payoffs[0,1]) and payoffs[1,1]==1
