import numpy as np
import pandas as pd

from experiments.poi_route_risk.prepare import trade_windows, build_clocks, clock, NS
from experiments.poi_route_risk.memory import interactions, children, ZoneMap
from experiments.poi_route_risk.paths import trace
from experiments.poi_route_risk.opening import session_contest
from experiments.poi_route_risk.repetition import opening_pairs


def test_trade_weighted_window_drops_left_boundary_and_excludes_future():
    t = np.array([0, 1, 60, 61]) * 10**9
    p = np.array([80., 100., 104., 200.])
    v = np.array([5, 3, 1, 80])
    result = trade_windows(t,p,v,np.array([60])*10**9,0)
    assert result["vw60"][0] == 101.
    assert np.isclose(result["sd60"][0], np.sqrt(3))


def test_break_and_rejection_require_observed_touch_and_30_seconds():
    p = np.r_[np.repeat(98.,3),100.,np.repeat(101.5,30),103.,100.,np.repeat(102.,30)]
    group = np.zeros(len(p),dtype=int)
    result = interactions(p,group,100.,0)
    assert [tuple(x[:4]) for x in result] == [(3,33,1,1),(35,65,-1,-1)]
    assert not len(interactions(p[:33],group[:33],100.,0))
    assert not len(interactions(np.r_[98.,np.full(40,102.)],np.zeros(41,int),100.,0))
    group[20:] = 1
    assert not len(interactions(p[:34],group[:34],100.,0))


def test_children_exclude_backdated_origins_and_require_post_event_source():
    t = np.array([11,12,13,14])
    born = np.array([8,11,12,13])
    levels = np.array([102.,103.,103.,105.])
    sc = np.array([500,50,200,500])
    kinds = np.array([1,1,0,1])
    result = children(t,born,levels,sc,kinds,10,13,100.,1)
    assert result["levels"] == 1 and result["confluent"] == 1
    assert result["max_scale"] == 200 and result["extent"] == 3.


def test_pre_target_risk_does_not_include_crash_after_target():
    t = np.arange(9,dtype="int64")*10**9
    bid = np.array([100.,100.,99.,101.,104.,103.,90.,92.,92.])
    result = trace(t,bid,bid+.2,0,1,104.,98.,97.,6)
    assert result["touch"] == 1 and np.isclose(result["pre_mae"],1.2)
    assert np.isclose(result["mae"],10.2) and np.isclose(result["mfe"],3.8)
    assert result["base_kind"] == "target" and np.isclose(result["base_cash"],2.8)
    assert result["base_exit_ns"] == t[5]


def test_shorts_mark_to_ask_and_skip_unsupported_future():
    t = np.arange(5,dtype="int64")*NS
    b = np.array([100.,100.,100.3,96.,95.])
    r = trace(t,b,b+.4,0,-1,97.,102.,104.,60)
    assert r["touch"]==1 and not r["complete"] and np.isnan(r["mfe"])
    assert np.isclose(r["pre_mae"],.7) and np.isclose(r["base_cash"],4.6)
    assert r["entry_px"]==b[1] and r["base_exit_ns"]==t[4]


def test_horizon_mark_and_timer_execution_have_different_support():
    t = np.array([0,1,2,7,9])*NS
    b = np.array([100.,100.,99.,104.,100.])
    result = trace(t,b,b+.2,0,1,110.,95.,90.,4)
    assert result["complete"] and result["touch"]==0
    assert np.isclose(result["mae"],1.2)
    assert result["base_kind"]=="unknown" and np.isnan(result["base_cash"])


def test_old_coordinates_remain_reconfirmations_after_break():
    r = children(np.array([3,11,13]),np.array([1,11,12]),np.array([102.,102.,103.]),
                 np.array([50,100,200]),np.array([0,1,0]),10,13,100.,1)
    assert r["new_levels"]==1 and r["reconfirmed"]==1 and r["confluent"]==0
    assert r["newq_max_scale"]==200 and r["newq_stops"]==1 and r["newq_origins"]==0


def test_all_four_native_clocks_and_publications_are_prefix_invariant():
    t = np.arange(100,dtype="int64")*NS
    b = (100+np.r_[np.arange(30),np.arange(30)[::-1],np.arange(40)])*NS
    a = b+200_000_000
    full = build_clocks(t,b,a,np.zeros(100,int))
    prefix = build_clocks(t[:62],b[:62],a[:62],np.zeros(62,int))
    assert set(full[0].sc)=={50,100,200,500}
    for later,earlier in zip(full,prefix):
        pd.testing.assert_frame_equal(later[later.t<=t[61]].reset_index(drop=True),earlier.reset_index(drop=True))


def test_unpublished_far_target_is_unavailable():
    s = pd.DataFrame(dict(t=np.arange(4)*NS,seg=0,bid=100.,ask=100.2))
    z = pd.DataFrame(dict(t=[NS,3*NS],born=[0,2*NS],sc=[200,500],center=[100.,106.],origin=[0,1]))
    m = ZoneMap(s,z)
    m.advance(NS)
    assert m.locations(100.1,4.)==(100.,{})
    m.advance(3*NS)
    assert m.locations(100.1,4.)==(100.,{1:106.})


def test_opening_expansion_matures_only_after_sustained_executable_side():
    o = clock("2026-06-03","08:00","Europe/London")
    times = o+np.arange(-3600,3700)*NS
    mid = np.r_[np.linspace(100.,110.,3600),110.,np.full(29,114.),111.,np.full(3669,114.)]
    s = pd.DataFrame(dict(t=times,bid=mid-.1,ask=mid+.1,seg=1))
    event = session_contest(s,"2026-06-03","London","Europe/London","08:00")
    assert event["side"]==1 and event["outcome"]=="expand" and event["mature_ns"]==o+60*NS
    s.loc[s.t>=o+40*NS,"seg"]=3
    assert session_contest(s,"2026-06-03","London","Europe/London","08:00")["outcome"]=="censored"


def test_opening_pairs_exclude_rolls_missing_days_and_immature_results():
    o = pd.DataFrame(dict(date=["2026-06-01","2026-06-02","2026-06-03","2026-06-04"],
        prior_date=[None,"2026-06-01","2026-06-02",None],symbol=["A","A","B","B"],venue="London",
        side=1,outcome="expand",decision_ns=[10,20,30,40],mature_ns=[25,28,35,45]))
    assert not opening_pairs(o).decidable.any()
