import numpy as np

from experiments.poi_selfcrit_90.visits import release, runs


def test_rearm_needs_sustained_cooling_and_resets_on_gap():
    flags = np.r_[np.ones(35), np.zeros(29), np.ones(35), np.zeros(30), np.ones(30), [-1], np.ones(30)]
    assert runs(flags.astype("int8")).tolist() == [[29,128],[158,159],[189,190]]


def test_direction_and_second_visit_compete_at_confirmation():
    rel = np.r_[np.ones(32)*1.6, np.ones(35)*-1.6]
    assert release(rel, 0, len(rel)-1, len(rel), False) == ("FORWARD",30)
    assert release(-rel, 0, len(rel)-1, 10, False) == ("NEW_VISIT",10)
    assert release(rel, 0, 25, len(rel), False) == ("UNKNOWN",-1)
    assert release(rel, 0, 25, len(rel), True) == ("NO_RELEASE",25)
