import numpy as np
from experiments.amplitude_trailing_v1 import spot_bars as spot


def bars(n=12):
    return np.tile([100.,100.3,99.7,100.,5.],(n,1))


def test_same_bar_order_remains_interval_but_virtual_exit_uses_next_open():
    f=bars();f[0]=[100.,103.,97.,101.5,9];f[1]=[102.,102.1,101.,101.4,2]
    result=spot.exits(f,0,1,98.,101.,3,-1.,0.,1.,.5)
    assert result[0]==1 and result[1]==2 and result[5]==1
    assert tuple(result[8:10])==(-2.,1.)


def test_close_only_stop_can_fill_beyond_level_and_next_missing_open_is_censored():
    f=bars();f[1]=[100.,100.1,97.,97.5,9];f[2]=[96.,97.,95.5,96.,7]
    result=spot.exits(f,0,1,98.,104.,9,-1.,0.,1.,.5)
    assert result[1]==-4. and result[5]==2
    assert tuple(result[8:10])==(-2.,-2.)
    f[2]=np.nan
    result=spot.exits(f,0,1,98.,104.,9,-1.,0.,1.,.5)
    assert result[0]==2 and np.isnan(result[1])
    assert result[8]==-2.


def test_common_bar_oco_tie_and_paid_entry_time():
    f=bars();f[0]=[100.,102.,98.,100.,9];f[1]=[101.,102.,100.,101.,3]
    menu=np.array([[.1,0,.8,.20,3,-1,0]])
    result=spot.outcomes(f,100.,98.,102.,menu,.5)[0]
    assert result[0,4]==1 and result[1,4]==1
    assert result[2,0]==0 and result[2,1]==0.
    assert result[0,1]==-1. and result[1,1]==1.  # both originally paid the next open 101


def test_existing_stop_cannot_loosen_after_retracement():
    stop=spot.trail(1.9,2.,-2.,.5,.35,1.,.50)
    assert stop==1.65
    assert spot.trail(1.1,2.,stop,.5,.35,1.,.50)==stop


def test_scan_entry_point_uses_only_completed_prefix_and_reports_missing_bars():
    f=bars(100);f[:,3]+=np.sin(np.arange(len(f)))*.25
    idx=np.array([48,60],np.int64)
    x,y=spot.scan(f,idx,.5)
    changed=f.copy();changed[48:]=np.nan
    x2,y2=spot.scan(changed,idx,.5)
    np.testing.assert_equal(x[0],x2[0])
    assert np.isfinite(x[0,:,:,0]).any()
    assert np.isnan(x2[1]).all()
    assert set(np.unique(y2[0,...,0]))<=set([2.,4.])
