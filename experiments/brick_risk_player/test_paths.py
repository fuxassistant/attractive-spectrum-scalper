import numpy as np

from .paths import brick_clock, oracle, trail
from .levels import LevelMemory, schedule

S = 10**9


def test_entry_batch_excluded_and_late_batch_counted_once():
    t = np.array([S, 2*S, 4*S, 9*S])
    h, n = brick_clock(t, np.array([7, 8, 4, 15]).cumsum(), S, 5*S, 10)
    assert (h, n) == (4*S, 12)
    assert brick_clock(t, np.array([7, 8, 4, 15]).cumsum(), S, 5*S, 20) == (5*S, 12)


def test_adversity_measured_only_until_first_hit():
    t = np.arange(6, dtype=np.int64)*S
    p = np.array([-2, -12, 12, 83, -75, 10])
    row = oracle(t, p, 0, 5, 0, 1)
    assert row[4+2*4] == 3*S and row[5+2*4] == 12
    assert row[1] == 75 and row[2] == 158


def test_trail_uses_liquidation_peak_and_waits_for_fill():
    t = np.arange(6, dtype=np.int64)*100_000_000
    p = np.array([-2, 10, 27, 31, 11, 7])
    out = trail(t, p, 0, 5, 0, t[-1], 1, 40, False,
                np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    assert out[0] == t[4] and out[1] == 2


def test_two_renko_bodies_must_be_consecutive_after_arming():
    t=np.arange(8,dtype=np.int64)*S
    v=np.array([-2,21,25,21,22,21,18,14])
    bt=t[[1,2,4,5,6]]
    direction=np.array([-1,-1,1,-1,-1])
    batch=np.array([2,1,1,1,1])
    assert trail(t,v,0,7,0,t[-1],1,40,True,bt,direction,batch)==(t[6],3)
    batch[1]=2
    assert trail(t,v,0,7,0,t[-1],1,40,True,bt,direction,batch)==(t[2],3)


def test_release_memory_only_after_response_is_observable():
    t=np.arange(71,dtype=np.int64)*S
    b=np.full(71,1000);b[20:]=1010
    a=b+2; seg=np.ones(71,dtype=int)
    for last,expected in ((29,0),(30,1),(35,1)):
        first=LevelMemory(t[:last+1],b[:last+1],a[:last+1],seg[:last+1]).at(100,t[last],-S,1)
        full=LevelMemory(t,b,a,seg).at(100,t[last],-S,1)
        np.testing.assert_allclose(first,full,equal_nan=True)
        assert first[-1]==expected
        if expected: assert first[-2]==1
    seg[25:]=2
    assert LevelMemory(t,b,a,seg).at(100,t[35],-S,1)[-1]==0


def test_coincident_calendar_anchors_and_specific_release_dates():
    from datetime import datetime, timezone
    jobs=dict(schedule("2026-09-04"))
    assert jobs[int(datetime(2026,9,4,12,30,tzinfo=timezone.utc).timestamp())*S]=="US_jobs"
    assert "US_jobs" not in dict(schedule("2026-09-03")).values()
    assert "LBMA_PM+US_JOLTS" in dict(schedule("2026-09-01")).values()
