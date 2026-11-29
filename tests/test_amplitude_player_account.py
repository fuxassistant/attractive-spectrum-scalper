import numpy as np
import pandas as pd

from experiments.amplitude_player_v1.account import choose_entries, choose_exits, cohort_dates, risk_path, score_book


def test_first_accepted_wall_and_three_matched_accounts():
    episodes = pd.DataFrame({"episode_id": [1000, 1120]})
    events = pd.DataFrame({
        "episode_id": [1000, 1000, 1000], "event_id": [2002, 2005, 2006], "decision_minute": [1001, 1002, 1003],
        "side": [1, -1, 1], "v_managed_cash": [-.4, .3, 20.0], "enter_primary": [False, True, True],
        "enter_active": [False, True, True],
    })
    plans = choose_entries(episodes, events)
    assert plans.primary.tolist() == [2005, -1]
    assert plans.mechanical.tolist() == [2002, -1]
    stops = pd.DataFrame({"event_id": [2005, 2002], "gate_status": [1, 0], "gate_minute": [1004, -1],
                          "stop_action": [2, 0]})
    selected = choose_exits(plans, events, stops)
    assert selected.query("role == 'same_entry_hard'").arm.tolist() == [0, 0]
    assert selected.query("role == 'player'").arm.tolist() == [2, 0]
    y = pd.DataFrame({"event_id": [2002, 2005, 2005], "arm": [0, 0, 2], "filled": [True]*3, "status": [1, 1, 1],
                      "net": [-1., .5, 1.], "gross": [-.5, 1., 1.5], "mae": [1., 0., 0.], "giveback": [1., .5, .1],
                      "hold_min": [1, 6, 4], "fill_minute": [1001,1002,1002], "exit_minute": [1002,1008,1006],
                      "amendments": [0,0,1], "strict": [False,True,True], "favorable": [False,True,True]})
    book = score_book(selected, y)
    assert book[book.role.eq("player")].net.sum() == 1.
    assert book[book.role.eq("same_entry_hard")].net.sum() == .5
    assert book[book.role.eq("mechanical_hard")].net.sum() == -1.
    assert book[book.role.eq("wait")].net.sum() == 0.
    assert (book.groupby("role").size() == 2).all()


def test_unobserved_trade_breaks_streak_and_does_not_create_a_cash_observation():
    row = pd.DataFrame(dict(episode_id=range(5), closed=[True,True,False,True,True],
                            unknown=[False,False,True,False,False], net=[-2.,-1.,np.nan,-3.,1.]))
    assert risk_path(row) == (6., 2)
    split = cohort_dates()
    assert len(split["primary"]) == 52
    assert not split["primary"].intersection(split["extension_only"])
    assert "2026-08-10" not in split["extended"] and "2026-09-10" not in split["extended"]
