import numpy as np
from experiments.poi_persistence.series import retest, size_allowed


def test_three_samples_beyond_wall_require_new_departure_and_return():
    paths = np.array([1., 1., 1., .1, .1, -.4, -.4, -.4])
    assert retest(paths) == (7,-1)
    assert retest(paths[:6]) == (-1,0)
    assert retest(np.array([.4,.4,.4])) == (-1,0)


def test_a_new_attempt_cannot_borrow_from_a_future_win():
    assert size_allowed(-3.,1.,4) == 4
    assert size_allowed(-3.2,1.,4) == 3
    assert size_allowed(-6.4,1.,2) == 0
