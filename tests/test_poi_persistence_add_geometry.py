import numpy as np
import pandas as pd

from experiments.poi_persistence.add_geometry import price_limit, passes_price_limit, tighten


def test_reward_room_is_shared_stop_to_marginal_fill_and_is_mirrored():
    assert price_limit(1,100.,1.,102.,1.)==100.5
    assert price_limit(-1,100.,1.,98.,1.)==99.5
    assert price_limit(1,100.,1.,102.,1.5)==100.2
    assert price_limit(-1,100.,1.,98.,1.5)==99.8


def test_inward_rounding_and_original_budget_cap_are_binding():
    assert price_limit(1,100.,1.,102.1,1.)==100.5
    assert price_limit(-1,100.,1.,97.9,1.)==99.5
    assert price_limit(1,100.,1.,120.,1.)==101.
    assert passes_price_limit(-1,99.5,99.5)
    assert not passes_price_limit(1,100.6,100.5)


def test_verified_cap_rejection_precedes_missing_two_lot_exit_but_missing_arrival_stays_unknown():
    old=pd.DataFrame(dict(side=[1,1],paid=100.,risk=1.,goal_px=102.,trigger_px=99.,signal="add_progress",
                          arrival_px=[100.6,np.nan],arrival_ns=[121,-1],entry_px=[100.6,np.nan],
                          reason=["exit_depth","add_support"],action=["add","wait"],qty=[1,0],
                          initial_end_ns=120,exit_ns=125,pnl=np.nan,incremental_pnl=np.nan,min_mark=np.nan,
                          planned_loss=np.nan,visible_entry_qty=1,visible_exit_qty=1,action_exit_ns=-1,
                          entry_ns=[121,-1],exit_px=np.nan,action_side=1))
    one=old.assign(pnl=-1.,min_mark=-1.,incremental_pnl=0.,entry_ns=-1,entry_px=np.nan,
                   qty=0,action="wait",action_side=0)
    result=tighten(old,one,1.)
    assert result.room_veto.tolist()==[True,False]
    assert result.pnl.iloc[0]==-1. and result.exit_ns.iloc[0]==121
    assert np.isnan(result.pnl.iloc[1])
