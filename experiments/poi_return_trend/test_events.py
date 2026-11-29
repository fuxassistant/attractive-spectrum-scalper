import numpy as np
import pandas as pd

from .events import route, select_maps, prior_visits


def path(values, supported=True, segments=None):
    stamps = np.arange(len(values), dtype='int64') * 10**9
    if segments is None:
        segments = np.ones(len(values),dtype='int64')
    return route(stamps, np.rint(np.array(values)*20).astype('int64'),
                 np.array(segments), 0, len(values), 0, 0, supported, 40)


def test_rejection_retest_hold_and_pass_retest_failure():
    for sign in (1, -1):
        a = path(sign*np.array([-3, -.5, -2, -4, -1, .35, -.4, -2]))
        assert [a[k] for k in ("approach_status","depart_status","return_status","hold_status")] == ["TOUCH","BOUNCE","RETURN","HOLD"]
        assert a["return_max_excursion"] == 4.
        assert a["touch_ns"] == 10**9 and a["resolution_ns"] == 7*10**9
        b = path(sign*np.array([-3, -.25, 2, 1, .5, -2]))
        assert b["depart_status"] == "PASS" and b["hold_status"] == "FAIL"


def test_jumps_and_gaps_arent_contacts_or_misses():
    assert path([-3,1,0])["approach_status"] == "JUMP"
    assert path([-3,0,2,-.6,0])["return_status"] == "JUMP"
    assert path([-3,-1],False)["approach_status"] == "GAP"
    assert path([-3,0,2],False)["return_status"] == "GAP"
    assert path([-3,0,2],True)["return_status"] == "NO_RETURN"
    assert path([-3,0,2,0],True)["hold_status"] == "UNRESOLVED"
    assert path([-3,0,2,0,-2],True,[1,1,1,2,2])["return_status"] == "GAP"


def test_map_excludes_later_publications():
    h = pd.DataFrame(dict(bank=["clock"]*4,bin=[6,5,6,6],published=[2,11,2,1],
        source=["A","B","A","C"],kind=["high","low","dwell","dwell"],day=["x","x","x","w"]))
    (row,) = select_maps(h,0.,10)
    assert row["center"] == 3. and row["published_ns"] == 2
    assert row["prior_days"] == 2 and row["kind"] == "mixed"
    assert row["prior_births"] == 3


def test_hysteresis_prior_visits_and_dwell_time():
    t=np.arange(7,dtype=np.int64)*10**9
    m=np.array([0,10,25,35,40,10,0])
    visits,dwell=prior_visits(t,m,0,6,0,6*10**9,0)
    assert visits==2 and dwell==3.
