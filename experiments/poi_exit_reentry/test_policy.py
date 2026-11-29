import numpy as np
import pandas as pd

from experiments.poi_exit_reentry.policy import action_values, account, quarantine_schedule


def quote_case():
    return pd.DataFrame([dict(side=1,exit_px=100.,s_entry_px=101.,o_entry_px=99.8,
        s_terminal_cash=2.,o_terminal_cash=-3.4,s_held_terminal=3.,s_held_mae=.5,
        s_mae=1.5,o_mae=3.5,o_pre_fill_held_mae=.4,o_entry_size=1,
        s_terminal_size=1)])


def test_add_keeps_first_leg_and_reverse_pays_delayed_close():
    v = action_values(quote_case())
    assert np.isclose(v.close_inc[0],-.2)
    assert np.isclose(v.reverse_inc[0],-3.6)
    assert np.isclose(v.add_inc[0],5.)
    assert np.isclose(v.add_risk[0],2.)
    assert np.isclose(v.reverse_risk[0],3.7)
    assert np.isclose(v.reverse_l1[0],-.2)
    assert np.isnan(v.add_l1[0])


def test_missing_future_never_becomes_a_known_zero_on_reverse_or_add():
    f = quote_case()
    f["o_entry_size"] = -1
    f[["s_entry_px","o_entry_px","s_terminal_cash","o_terminal_cash"]] = np.nan
    v = action_values(f)
    assert v[["close_inc","reverse_inc","reverse_l1","add_inc","add_l1"]].isna().all().all()


def test_account_reserves_past_next_parent_entry_only_on_open_extensions():
    sec = 10**9
    df = pd.DataFrame({"decision_ns":np.array([0,10,1000])*sec,
                       "exit_ns":np.array([5,15,1050])*sec})
    assert account(df,np.array(["add","hold","close"]),5).tolist()==[True,False,True]
    assert account(df,np.array(["close","close","close"]),5).all()


def test_full_schedule_quarantines_a_missing_parent_before_its_next_offer():
    at = pd.Timestamp("2026-06-05T15:00:00Z").value
    t = at+np.arange(3,dtype="int64")*4500*10**9
    scheduled = pd.DataFrame(dict(date="2026-06-05",decision_ns=t))
    g = pd.DataFrame(dict(decision_ns=[t[0],t[2]],exit_ns=[t[0]+10**9,t[2]+10**9],
                          can_extend=True,parent_cash=2.,ny_close=t[-1]+12000*10**9,
                          close_inc=0.,hold_inc=4.,reverse_inc=-2.,add_inc=7.))
    cash,state = quarantine_schedule(scheduled,g,["close","hold"],5,"inc")
    assert state.tolist()==["resolved","unknown_parent","displaced"]
    np.testing.assert_allclose(cash,[2.,np.nan,0.],equal_nan=True)
