import pytest
import numpy as np
from experiments.landmark_level_routes.paths import NS,LAT
from experiments.poi_reversal_cost.test_replay import tape
from experiments.poi_reversal_cost.boundary import protected_exit
from experiments.poi_reversal_cost.stall_zone import dwell


@pytest.mark.parametrize("side",[1,-1])
def test_reversal_after_touch_exits_on_observed_side(side):
    data=tape([100+side*x for x in (0,2,3,4,3.4,2,1)])
    pnl,end=protected_exit(data,0,5*NS,side,100+2*side,.5)
    assert end==4*NS+LAT
    assert pnl==pytest.approx(3.2)


def test_stop_before_touch_keeps_original_loss():
    data=tape([100,97,95,98,103,103])
    assert protected_exit(data,0,4*NS,1,102,1.)[0]==pytest.approx(-5.2)


def test_new_zone_uses_duration_not_number_of_ticks_and_excludes_future():
    times=np.array([0,26,27,28,29,30,31])*NS
    mid=np.array([101,100,100,100,100,100,90])
    assert dwell(times,mid,0,5,30*NS)==pytest.approx((101,26/30))
