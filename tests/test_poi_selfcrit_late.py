import numpy as np
import pytest

from experiments.poi_selfcrit_90.late_state import occupancy


@pytest.mark.parametrize("series,outcome", [
    (np.r_[np.ones(240)*1.2, np.zeros(60)], "FORWARD"),
    (np.r_[np.ones(239)*1.2, np.zeros(61)], "MIXED"),
    (np.ones(300)*-1.2, "BACK"),
    (np.ones(300)*0.5, "INSIDE"),
    (np.ones(299), "UNKNOWN"),
    (np.r_[np.ones(299), np.nan], "UNKNOWN"),
])
def test_occupancy_requires_full_observed_window(series, outcome):
    assert occupancy(series) == outcome
