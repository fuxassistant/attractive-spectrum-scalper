import numpy as np
import pandas as pd

from experiments.landmark_level_routes.paths import observe_route, fill_trade
from experiments.landmark_level_routes.calendar import market_clocks

NS = 10**9


def route(seconds, offset, segments=None):
    times = np.asarray(seconds, dtype=np.int64) * NS
    mid = 2000 + np.asarray(offset, dtype=np.int32)
    segments = np.ones(len(times), dtype=np.int32) if segments is None else np.asarray(segments, dtype=np.int32)
    return observe_route(times, mid, segments, 0, len(times), times[0], times[-1] + 1, True, 2000, 1)


def test_jump_over_is_not_a_contact():
    result = route([0, 1, 2], [-80, 20, 60])
    assert result[0] == -2 and result[1] == -1


def test_gap_cannot_erase_an_observed_bounce_or_imply_acceptance():
    result = route([0, 1, 2, 3, 4], [-80, -5, -42, 20, 40], [1, 1, 1, -1, 3])
    assert result[0] == 1 and result[1] == 1 and result[2] == -1


def test_acceptance_clock_restarts_and_role_changes_only_after_retest():
    result = route([0, 1, 2, 16, 30, 31, 44, 57, 61, 64, 65], [-90, -8, 41, 21, 16, 24, 23, 22, 25, 5, 44])
    assert tuple(result[:5]) == (1, 0, 1, 1, 1)
    assert result[7] == 61 * NS


def test_acceptance_occurs_at_timer_between_quotes_and_respects_boundary_quote():
    times=[0,1,2,15,29,34,35]
    result=route(times,[-80,-5,26,23,24,4,42])
    assert result[7]==32*NS and result[8]==34*NS and result[4]==1
    on_boundary=route([0,1,2,15,29,32,35],[-80,-5,26,23,24,4,42])
    assert on_boundary[2]==0


def test_trade_uses_executable_quotes_after_latency():
    t = np.array([0, 100_000_000, NS, NS+100_000_000, 2*NS], dtype=np.int64)
    b = np.array([1000,1001,1044,1039,1039], dtype=np.int32)
    for side in [1, -1]:
        bb, aa = (b,b+2) if side==1 else (2000-b-2,2000-b)
        cash, end, _ = fill_trade(t,t,bb,aa,np.ones(len(t),np.int32),0,side,40,20,2*NS)
        assert cash == 3.6 and end == NS+100_000_000


def test_holidays_and_market_clock_time_zones():
    clocks = dict((name,stamp) for stamp,name in market_clocks("2026-09-25"))
    assert "SGE_open" not in clocks and "NYSE" in clocks
    pre_dst = dict((name,stamp) for stamp,name in market_clocks("2026-03-06"))
    post_dst = dict((name,stamp) for stamp,name in market_clocks("2026-03-10"))
    assert pd.Timestamp(pre_dst["NYSE"], tz="UTC").hour == 14
    assert pd.Timestamp(post_dst["NYSE"], tz="UTC").hour == 13


def test_previous_week_feedback_never_uses_current_outcome_future_mark_or_other_contract():
    from experiments.landmark_level_routes.memory import snapshots
    dates = ["2026-07-03","2026-07-06","2026-07-06","2026-07-13"]
    stamps = [pd.Timestamp(d,tz="UTC").value + i*100*NS for i,d in enumerate(dates)]
    grid = pd.DataFrame([dict(day=d,now=t,deadline=t+30*NS,bin=100,symbol=s,side=1,rid=i,
                              touch=1,reject=1,accepted=0)
                         for i,(d,t,s) in enumerate(zip(dates,stamps,["A","A","A","B"]))])
    births = pd.DataFrame([dict(day=d,symbol="A",bin=100,bank="clock",source="London",kind="low",published=t)
                           for d,t in zip(dates[:3],stamps[:3])])
    features, _ = snapshots(grid,births)
    assert features.pw_bounces.tolist() == [0,1,1,0]
    assert features.clock_n.tolist() == [1,2,3,0]
    altered = grid.iloc[:3].copy()
    altered.loc[2,["reject","touch"]] = [0,0]
    replay, _ = snapshots(altered,births)
    pd.testing.assert_frame_equal(features.iloc[:3],replay)


def test_two_level_ledger_records_reason_and_exact_execution_time(monkeypatch):
    from experiments.landmark_level_routes import two_levels
    t=np.array([0,NS,NS+100_000_000,2*NS,2*NS+100_000_000,4*NS,5*NS],dtype=np.int64)
    bid=np.array([1000,1000,1000,1052,1050,1035,1035],dtype=np.int32)
    monkeypatch.setattr(two_levels,"tape",lambda day:(t,t,bid,bid+2,np.ones(len(t),dtype=np.int32)))
    row=dict(day="2026-08-03",deadline=4*NS,now=0,bin=200,side=-1,touch=1,touch_ns=NS,
             complete=1,retest=0,retest_ns=-1)
    targets={211:dict(source="London",kind="low",published=0)}
    got=two_levels.simulate((row["day"],[(row,targets)])).set_index("rule")
    assert got.loc["touch","route_status"]==1
    assert got.loc["touch","route_end"]==2*NS+100_000_000
    assert got.loc["touch","route_cash"]==4.8
    assert got.loc["role","route_status"]==0 and got.loc["role","route_end"]==-1
