import numpy as np
from .profiles import distributions


def test_volume_and_time_centers_can_separate_and_are_prefix_only():
    t=np.array([0,5,10,15],np.int64)
    mid=np.array([100.,100.5,110.,1000.])
    pt=np.array([1,3,8,10],np.int64)
    px=np.array([100.,100.5,100.5,500.])
    size=np.array([2,4,2,999])
    result=distributions(t,mid,pt,px,size,0,10)
    assert result["time_center"]==100.
    assert result["volume_center"]==100.5
    assert result["volume"]==8
    assert result["overlap"]==.75
