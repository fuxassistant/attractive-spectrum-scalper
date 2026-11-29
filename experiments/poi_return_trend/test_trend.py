import numpy as np
import pandas as pd

from .trend import MINUTE, SECOND, averages


def sample():
    seconds = np.arange(3601, dtype="int64")
    stamp = seconds * SECOND
    mid = 100. + seconds / 600.
    segment = np.ones(len(stamp), dtype="int32")
    trades = pd.DataFrame(dict(ts_recv=stamp[::300], price=mid[::300], size=np.arange(1,14)))
    return stamp, mid, segment, trades


def test_completed_closes_and_true_vwap_match_direct_calculation_and_prefix():
    t, mid, seg, tr = sample()
    now = 31*MINUTE + 13*SECOND
    vals = averages(t,t,mid,seg,tr,0,np.array([now])).iloc[0]
    closes = np.arange(12,32)*60 - 1
    assert np.isclose(vals.sma20, mid[closes].mean())
    selection = tr[(tr.ts_recv>now-20*MINUTE)&(tr.ts_recv<=now)]
    assert np.isclose(vals.vwap20, np.average(selection.price,weights=selection["size"]))
    truncated = averages(t[t<=now],t[t<=now],mid[t<=now],seg[t<=now],tr[tr.ts_recv<=now],
                         0,np.array([now])).iloc[0]
    pd.testing.assert_series_equal(vals,truncated)


def test_window_open_left_closed_right_and_continuity_reset():
    t,mid,seg,tr=sample()
    at=40*MINUTE
    result=averages(t,t,mid,seg,tr,0,np.array([at])).iloc[0]
    subset=tr[tr.ts_recv.between(20*MINUTE,at,inclusive="right")]
    assert np.isclose(result.vwap20,np.average(subset.price,weights=subset["size"]))
    seg[t>=30*MINUTE]=2
    clipped=averages(t,t,mid,seg,tr,0,np.array([at])).iloc[0]
    assert np.isnan(clipped.sma20) and np.isnan(clipped.vwap20) and np.isnan(clipped.vwap_utc)
    assert np.isfinite(clipped.move5_usd)


def test_empty_trade_window_and_event_unavailable_preserve_masks():
    t,mid,seg,tr=sample()
    f=averages(t,t,mid,seg,tr.iloc[:0],0,np.array([-1,40*MINUTE]))
    assert f.iloc[0].isna().all()
    assert np.isnan(f.vwap20.iloc[1]) and f.volume20.iloc[1]==0 and np.isfinite(f.sma20.iloc[1])


def test_midnight_initialization_boundary_precedes_first_valid_quote():
    t,mid,seg,tr=sample()
    seg[0]=-1
    f=averages(t,t,mid,seg,tr,0,np.array([40*MINUTE]))
    known=tr[tr.ts_recv<=40*MINUTE]
    assert np.isclose(f.vwap_utc.iloc[0],np.average(known.price,weights=known["size"]))
