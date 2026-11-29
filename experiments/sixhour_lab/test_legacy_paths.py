import numpy as np
import pandas as pd

from .legacy_residual import episodes
from .legacy_trades import alternatives
from .legacy_turnover import replay
from .legacy_hypotheses import mature_outcomes


def test_close_trigger_fills_at_next_open_and_respects_parent_exit():
    clock = np.arange(5, dtype=np.int64) * 60000
    price = np.array([100., 102., 104., 103., 101.])
    close = np.array([101., 104., 103., 102., 101.])
    result = alternatives(clock, price, price+5., price-5., close, np.ones(5), 0, 4, 1, .25)
    assert result["parent"] == .5
    assert result["confirm"] == -1.5
    assert result["wait3"] == -2.5
    assert result["trail"] == 2.5 and result["trail_exit"] == 180000
    assert not result["pullback_filled"]


def test_unknown_crossing_an_open_hole_and_unclosed_command_are_retained():
    rows = pd.DataFrame(dict(day=["2026-01-02"]*4, available_ms=[0, 180000, 360000, 540000],
        intended_position=[1, -1, 0, 1], previous_position=[0, 1, -1, 0], predicted_advantage=[1.]*4,
        phase=[1]*4, dec_seg=[1, 1, 2, 2], fill_seg=[1, 1, 2, 2],
        fill_ask=[100.4, 103.4, 99.4, 98.4], fill_bid=[100., 103., 99., 98.]))
    out = episodes(rows)
    assert len(out) == 3 and np.isclose(out[0]["payout"], 2.6)
    assert np.isnan(out[1]["payout"]) and np.isnan(out[2]["payout"])
    assert out[1]["reverse"] == 1 and out[1]["known_ms"] == 360100


def test_positive_switch_advantage_can_fail_margin_and_calendar_always_flattens():
    e = np.zeros((2,64))
    close = np.array([100.,102.])
    eligible = np.ones(2,dtype=np.bool_)
    args = (e, close, close, np.array([102., 102.]), eligible, eligible, np.array([1,0]),
            np.zeros((64,68)),np.zeros(64),np.zeros((3,64)),np.array([0.,0.,.10]),
            10000.,0,10000.,.225,100.,2.,10000.)
    parent = replay(*args,0.,False)
    stalled = replay(*args,1.,False)
    assert np.isclose(parent[0], 10001.55) and parent[5].tolist()==[1,0]
    assert stalled[0]==10000. and stalled[5].tolist()==[0,0]


def test_mechanical_feedback_waits_for_fill_publication_and_keeps_adverse_cost():
    t=np.arange(11,dtype=np.int64)*180000
    price=np.array([100.,99.,101.,100.8,100.1,100.4,101.,102.,102.,104.,105.])
    eligible=np.ones(len(t),dtype=bool)
    phase=np.ones(len(t),dtype=np.int8)
    phase[8:]=0
    sides=np.ones(len(t),dtype=np.int8)
    sides[2:5]=-1
    out=mature_outcomes(t,t,price,price,np.ones(len(t)),phase,eligible,sides,price+2,0)
    assert int(out[0,0])==0 and int(out[0,1])==2 and int(out[0,2])==t[2]+60000
    assert np.isclose(out[0,4],.55) and np.isclose(out[0,5],1.45)
    disturbed=price.copy()
    disturbed[3:]+=20
    other=mature_outcomes(t,t,disturbed,disturbed,np.ones(len(t)),phase,eligible,sides,price+2,0)
    assert np.array_equal(out[0],other[0])
