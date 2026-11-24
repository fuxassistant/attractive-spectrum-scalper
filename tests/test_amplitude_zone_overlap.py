import numpy as np
from experiments.amplitude_trailing_v1.zone_overlap import compatibility, path_measures


def test_future_edge_visits_require_opposite_edge_and_return():
    assert path_measures(np.array([1., 1., 9., 9., 1.]), 0., 10., 0.) == (1, 1, 1.)
    assert path_measures(np.array([5., 9., 1., 1.]), 0., 10., 0.) == (1, 0, 1.)
    assert path_measures(np.array([23., 24.]), 0., 10., 0.) == (0, 0, 0.)


def test_tilt_moves_from_original_clock_and_normalizes_price():
    elapsed = np.arange(1, 7)
    neutral = np.array([1., 5., 9., 11., 4., 0.])
    assert path_measures(neutral+elapsed*.20, 0., 10., .20) == path_measures(neutral, 0., 10., 0.)


def test_roll_can_be_impossible_from_formation_alone():
    assert compatibility(100., 102., 100., 102.) == (1., 0., 1., True)
    assert not compatibility(100., 102., 102., 104.)[-1]
    assert not compatibility(100., 100.6, 100.05, 100.45)[-1]
