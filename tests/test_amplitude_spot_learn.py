import numpy as np
import pandas as pd
import pytest

from experiments.amplitude_trailing_v1.spot_learn import (
    COLUMNS,GEOM_FEATURES,config,daily,executed,family_columns,make_x,phase,
    sample_slots,select_actions,timing,years_allowed,
)


def minute(utc):
    return pd.Timestamp(utc,tz="UTC").value//60_000_000_000


def test_local_landmarks_follow_separate_daylight_transitions():
    m=np.array([minute(t) for t in ["2019-03-04 13:27","2019-03-11 12:27","2019-04-01 12:27"]])
    a=timing(m);names=COLUMNS[len(GEOM_FEATURES):]
    assert a[:,names.index("us_0830_pre")].tolist()==[1,1,1]
    assert a[:,names.index("dst_mismatch")].tolist()==[0,1,0]
    assert len(family_columns("tree_no_clock"))==len(GEOM_FEATURES)
    assert COLUMNS.index("cycles") not in family_columns("tree_no_life")


def test_two_phase_grid_and_training_sampler_are_prefix_functions():
    m=minute("2020-01-02 00:15")+np.arange(12)*6
    assert phase(m).tolist()==[0,1]*6
    assert np.array_equal(sample_slots(m[:5],3),sample_slots(m,3)[:5])
    x=np.ones((len(m),3,2,16),dtype="f4");x[4:,0,0]=np.nan
    k,known,r=make_x(m,x);cut=make_x(m[:6],x[:6])
    assert np.array_equal(k[:6],cut[0]) and not known[4,0] and r[4,0]==0


def test_plans_use_only_supported_geometry_and_cash_after_cost():
    v=np.zeros((3,6,18,4));v[:,:,:,1]=.5;v[:,:,:,0]=.1
    v[:,1,7,0]=1.;v[:,2,4,0]=.8
    ok=np.ones((3,6),bool);ok[1,:]=False;ok[2,1]=False
    risk=np.ones((3,6));cfg=config()
    assert select_actions(v,ok,risk,cfg,"tree_full")["tree_full/cash@0.00"].tolist()==[25,-1,40]
    assert select_actions(v,ok,risk,cfg,"tree_horizontal")["tree_horizontal/cash@0.00"].tolist()==[40,-1,40]
    v[:,:,:,0]=.1
    assert np.all(select_actions(v,ok,risk,cfg,"tree_full")["tree_full/cash@0.00"]==-1)


def test_standing_bounds_keep_unknowns_and_no_fill_separate():
    n=4;x=np.ones((n,3,2,16))*2;y=np.full((n,6,18,12),np.nan)
    y[0,0,0,[0,1,2,3,4,8,9,10,11]]=[1,1,.1,.2,1,-.5,2,.1,.6]
    y[1,0,0,0]=2;y[2,0,0,[0,1,8,9]]=[0,0,0,0]
    z=executed(y,x,np.array([0,0,0,-1]),.5)
    assert z["cash"].tolist()==[.5,0,0,0] and z["unknown"].tolist()==[False,True,False,False]
    assert z["standing_ambiguous"].sum()==1 and z["standing_unknown"].sum()==1
    assert z["standing_low"][0]==-1 and z["standing_high"][0]==1.5
    assert sum(z["standing_favorable_lower"])==0 and sum(z["standing_favorable_upper"])==1
    mm=minute("2020-01-02 00:15")+np.arange(n)*6
    d=daily(mm,z);assert d.phase.tolist()==[0,1] and d.slots.tolist()==[2,2]


def test_fit_rejects_future_year_before_attempting_file_access(tmp_path):
    with pytest.raises(ValueError,match="2012-2022"):years_allowed(tmp_path,2023,"fit")
    with pytest.raises(ValueError,match="2023-2025"):years_allowed(tmp_path,2026,"apply")
