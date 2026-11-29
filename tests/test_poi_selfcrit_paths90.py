import numpy as np

from experiments.poi_selfcrit_90.path_audit import continuous_event, race


def test_clock_requires_thirty_observations_and_no_future():
    sample = np.r_[np.ones(29), 0., np.ones(30), -np.ones(31)]
    assert race(sample[:59], 1., -1.) == ("TIMEOUT", -1)
    assert race(sample, 1., -1.) == ("FORWARD", 59)


def test_first_reverse_survives_later_recovery():
    sample = np.r_[-np.ones(30), np.ones(30)]
    assert race(sample, 1., -1.) == ("BACK", 29)
    assert race(-sample, 1., -1.) == ("FORWARD", 29)


def test_intrasecond_retest_interrupts_native_dwell():
    sec = 10**9
    times = np.array([0,29*sec+100_000_000,29*sec+200_000_000])
    values = np.array([1.1,0.,1.1])
    assert continuous_event(times, values, 45*sec, 1., -1.) == ("TIMEOUT",-1)
    assert continuous_event(times, values, 60*sec, 1., -1.) == ("CONTINUE", times[-1]+30*sec)
