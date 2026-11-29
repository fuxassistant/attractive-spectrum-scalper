import numpy as np
import pandas as pd
from .native import observe, NS
from .calendar import active_clocks, phases


def synthetic(t,mid,seg=None):
    time=np.array(t,dtype=np.int64)
    p=np.array(mid,dtype=np.int64)
    return time,time,p,p+2,np.ones(len(p),np.int32) if seg is None else np.array(seg,np.int32)


def test_boundary_quote_has_no_effect_on_completed_range():
    ns=NS
    values=synthetic([ns,2*ns,3*ns,4*ns],[1000,1000,1010,1300])
    row=observe(values,2*ns,4*ns,False)
    assert row["range"]==1 and row["dx"]==1
    assert row["big8"]==0 and row["flat2"]==1


def test_unordered_touch_and_gap():
    ns=NS
    values=synthetic([ns,2*ns,3*ns,4*ns,5*ns],[1000,1000,975,1083,1000])
    r=observe(values,2*ns,5*ns,False)
    assert r["big8"]==1 and r["long4"]==0 and r["short4"]==0
    t,raw,b,a,seg=values
    assert not observe((t,raw,b,a,np.array([1,1,-1,2,2])),2*ns,5*ns,False)["supported"]


def test_midnight_requires_a_fresh_snapshot_and_no_cross_reset_fill():
    values=synthetic([0,NS//3,NS,2*NS],[0,1000,1002,1005],[-1,1,1,1])
    assert not observe(values,0,2*NS,False)["supported"]
    r=observe(values,0,2*NS,True)
    assert r["supported"] and r["reset_start"] and np.isnan(r["long4"])


def test_calendar_closed_venues_and_overlaps():
    assert all("SGE" not in name for _,names in active_clocks("2026-09-25") for name in names)
    stamp=pd.Timestamp("2026-09-01 14:00",tz="UTC").value
    cal=dict(active_clocks("2026-09-01"))
    assert set(cal[stamp])=={"LBMA_PM","US_JOLTS"}
    before,after=phases(np.array([stamp-1,stamp,stamp+15*60*NS]),[(stamp,("LBMA_PM",))],"LBMA_PM")
    assert before.tolist()==[True,False,False]
    assert after.tolist()==[False,True,False]


def test_gap_after_fill_cannot_revoke_known_exit():
    from .clock_trades import bracket
    t=np.array([NS,2*NS,2*NS+100000000,3*NS,3*NS+100000000,4*NS,5*NS])
    data=synthetic(t,[1000,1000,1001,1044,1037,1010,1000],[1,1,1,1,1,-1,3])
    # The actual ask paid is 1003 ticks. A take at +4 sends a market order, which
    # executes at 1037 rather than the threshold.
    assert bracket(data,2*NS,1)==(3.4,3*NS+100000000,"take")


def test_current_outcomes_cannot_change_current_memory():
    from .policy import memory
    frame=pd.DataFrame([dict(day=f"2026-06-{day:02d}",bank="trend",relative=1,trend180=1.,ahead_dist=.5,
                             success8=1.,cash=2.) for day in range(1,7) for _ in range(4)])
    cats=np.full(len(frame),"post_open")
    all_values=memory(frame,cats)
    frame.loc[frame.day>="2026-06-05",["success8","cash"]]=[0.,-9.]
    changed=memory(frame,cats)
    pd.testing.assert_frame_equal(changed[frame.day<="2026-06-05"],all_values[frame.day<="2026-06-05"])
    assert changed.loc[frame.day=="2026-06-06","history_cash"].max()<2
