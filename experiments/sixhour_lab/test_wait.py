import numpy as np
from .wait_bricks import points


def test_one_offer_per_published_quote_and_cancel_when_target_is_passed():
    t=np.arange(5,dtype=np.int64)
    prices=np.array([100.,97.,97.6,103.,99.])
    assert points(t,prices,np.ones(5),0,5,0,1,102.,.5)==([0,1,2],2)
