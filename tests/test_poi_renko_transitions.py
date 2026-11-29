import numpy as np
import pandas as pd
import pytest

from experiments.poi_renko_transitions.study import LevelBook, race
from experiments.poi_renko_transitions.contact import arrivals


def test_impulse_publishes_only_after_three_distinct_prints_and_stop_after_reversal():
    book = LevelBook()
    for i in (1, 2):
        book.print(i, i-1, i, 1)
    assert book.levels == []
    book.print(3, 2, 4, 1)
    assert book.levels == [(3, 1, 0, "origin")]
    book.print(6, 3, 2, -1)
    assert book.levels[-1] == (6, 3, 4, "stop")


def test_race_observes_quotes_after_decision_and_pays_both_sides():
    t = np.arange(9, dtype="int64") * 10**9
    bid = np.array([99., 99., 100., 101., 104., 103., 103., 103., 103.])
    ans = race(t, bid, bid + .2, np.ones(9, bool), 10**9, 100., 1, 4., 6)
    assert ans[0] == "continue"
    assert np.isclose(ans[1], 103. - 100.2)
    assert np.isclose(ans[2], 100. - 103.2)
    assert ans[3] == t[2] and ans[4] == t[5]


def test_quiet_and_censored_paths_are_distinct():
    t = np.arange(9, dtype="int64") * 10**9
    bid = np.full(9, 100.)
    valid = np.ones(9, bool)
    assert race(t, bid, bid + .2, valid, t[1], 100., -1, 4., 5)[0] == "consolidate"
    valid[4] = False
    assert race(t, bid, bid + .2, valid, t[1], 100., -1, 4., 5)[0] == "censored"


def test_contacts_and_roles_are_invariant_to_future_extension():
    mid = np.r_[np.full(650,100.),101,102,103,np.full(650,104.),
                np.linspace(104,100,61),np.full(40,100.),np.linspace(100,115,21)]
    now = pd.Timestamp("2026-07-08T13:00Z").value
    times = now+np.arange(len(mid))*10**9
    s = pd.DataFrame(dict(mid=mid,entry=True,available_ns=times,t_ns=times))
    contacts = arrivals(s,0)
    assert contacts
    i = min(contacts)
    assert contacts[i]["arrival_px"] == 100.
    assert contacts[i]["arrival_role"] == -1
    assert contacts[i]["arrival_published_ns"] < times[i]
    assert arrivals(s.iloc[:i+1],0) == {i:contacts[i]}
    assert arrivals(s.iloc[:i],0) == {}


@pytest.mark.parametrize("sign", [-1,1])
def test_wide_unresolved_is_not_consolidation(sign):
    t = np.arange(8)*10**9
    b = np.array([100.,100.,99.,97.,103.,101.,100.,100.])
    assert race(t,b,b+.2,np.ones(8,bool),t[0],100.,sign,4.,5)[0]=="unresolved"


def test_target_stays_unknown_until_published_and_only_ahead_is_named():
    b = LevelBook()
    mid = np.array([100.,101.,102.,103.,104.,103.,102.])
    for i in (1,2,3):
        b.print(i,mid[i-1],mid[i],1)
    assert b.snapshot(mid,3,1)["named_target"] == 0
    snapshot = b.snapshot(mid,3,-1)
    assert snapshot["target_px"] == 100. and snapshot["target_distance"] == 3.5
