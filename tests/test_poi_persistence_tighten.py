import numpy as np
import pandas as pd

from experiments.poi_persistence.replay import Book
from experiments.poi_persistence.tighten import amendment, add_allowed, depth_cash


def quotes(bid, ask_qty=3, bid_qty=3):
    t=np.arange(len(bid))*100_000_000
    b=np.array(bid,float)
    return Book(t,b,b+.1,np.full(len(t),bid_qty),np.full(len(t),ask_qty))


def test_no_amend_or_add_when_original_target_fires_while_command_in_flight():
    market=quotes([100.,100.5,100.5,102.,101.,101.])
    outcome=amendment(market,1,100.,102.,1.,0,200_000_000,550_000_000,100_000_000)
    assert outcome["state"]=="old_trigger"


def test_shared_breakeven_at_arrival_exits_original_without_adding():
    market=quotes([100.,100.5,100.6,99.9,99.8,99.7,99.7])
    outcome=amendment(market,1,100.,102.,1.,0,200_000_000,590_000_000,100_000_000)
    assert outcome["state"]=="stop_on_arrival"
    assert not outcome["added"]
    np.testing.assert_allclose(outcome["first_cash"],-.2)


def test_ratio_mirrors_and_old_stop_cannot_increase_risk():
    assert add_allowed(1,100.,102.,101.,1.)
    assert add_allowed(-1,100.,98.,99.,1.)
    assert not add_allowed(1,100.,102.,101.1,1.)
    assert not add_allowed(-1,100.,98.,98.9,1.)
    assert not add_allowed(1,100.,110.,103.2,1.)


def test_two_lot_exit_with_one_visible_unit_is_unknown_only_for_added_arm():
    market=quotes([100.1,100.5,100.6,100.6,100.7,99.9,99.8,99.7],bid_qty=1)
    outcome=amendment(market,1,100.,102.,1.,0,200_000_000,750_000_000,100_000_000)
    assert outcome["added"] and outcome["state"]=="exit_depth"
    np.testing.assert_allclose(outcome["first_cash"],-.2)
    assert np.isnan(outcome["combined_cash"])


def test_depth_close_uses_combined_two_lot_execution_and_preserves_control():
    base=dict(date="D",exit_ns=14,side=1,paid=100.,entry_px=100.6,exit_px=99.8,
              pnl=np.nan,initial_pnl=1.0,incremental_pnl=np.nan,outcome="exit_depth")
    paths=pd.DataFrame([dict(base,rule="tight_add",reason="exit_depth"),
                        dict(base,rule="tight_only",reason="stop")])
    depth=pd.DataFrame([dict(date="D",exit_ns=14,bid2=99.75,ask2=99.95)])
    out=depth_cash(paths,depth)
    np.testing.assert_allclose(out.loc[0,"pnl"],-1.10)
    assert np.isnan(out.loc[1,"pnl"])
