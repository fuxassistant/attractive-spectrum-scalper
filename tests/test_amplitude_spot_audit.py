from zipfile import ZipFile

import numpy as np
import pytest

from experiments.amplitude_trailing_v1 import spot_bars as spot
from experiments.amplitude_trailing_v1 import spot_learn
from experiments.amplitude_trailing_v1.spot_native_audit import closed_trade, standing


def test_source_duplicate_and_utc_off_grid_rejected(tmp_path):
    header='timestamp_ms,open,high,low,close,tick_volume\n'
    for second in [0,61001]:
        source=tmp_path/(str(second)+'.zip')
        with ZipFile(source,'w') as z:
            z.writestr('xauusd_m1_full.csv',header+'0,100,100,100,100,3\n'+f'{second},100,100,100,100,3\n')
        with pytest.raises(ValueError,match='Nonmonotone|off-minute'):
            list(spot.years(source,1970,1971))


def test_missing_open_bar_stays_censored_while_ideal_exit_already_filled():
    b=np.tile(np.array([100.,100.8,99.2,100.5,4]),(12,1))
    b[0]=[100,101.5,97.8,97.9,10];b[1]=np.nan
    params=(b,0,1,98.,101.,3,-1.,.5,1.,.50)
    r=spot.exits(*params)
    np.testing.assert_allclose(r[:8],closed_trade(*params),equal_nan=True)
    np.testing.assert_allclose(r[8:],standing(*params),equal_nan=True)
    assert r[0]==2 and np.isnan(r[1]) and (r[8],r[9])==(-2,1)


def test_fee_once_only_paid_completed_orders_and_trailing_activation_feasibility():
    y=np.zeros((4,6,18,12));y[0,0,0,:]=[1,1.20,.30,.40,1,2,1,0,.70,1.50,.10,.30]
    y[1,0,0,:]=[0,0,np.nan,np.nan,np.nan,np.nan,1,np.nan,0,0,np.nan,np.nan]
    y[2,0,0,:]=[2,np.nan,np.nan,np.nan,1,np.nan,1,np.nan,.10,.20,.1,.2]
    g=np.ones((4,3,2,16));action=np.array([0,0,0,-1])
    r=spot_learn.executed(y,g,action,.50)
    np.testing.assert_allclose(r['cash'],[.7,0,0,0]);assert r['unknown'].tolist()==[False,False,True,False]
    np.testing.assert_allclose(r['standing_low'],[.2,0,-.4,0]);np.testing.assert_allclose(r['standing_high'],[1.,0,-.30,0])
    assert spot.trail(1.0,1.0,-1.,.5,.4,1,.2)==.6
    assert spot.trail(1.0,1.0,-1.,.5,.4,1,.8)==-1.
