import numpy as np

from experiments.poi_range_ssl.data import label_path, HORIZONS
from experiments.poi_range_ssl.execution import settle_entry, market_exit
from experiments.poi_range_ssl.evaluate import schedule
from experiments.poi_range_ssl.learn import monotone_excursion


def test_crossing_and_endpoint_can_disagree():
    path = np.zeros(5400)
    path[2:20] = 2.5
    targets, events = label_path(path, 0., -1., 1.)
    assert len(targets) == len(HORIZONS)
    assert tuple(targets[0]) == (5, 2, 0)
    assert events[0] == 2
    assert events[1] == 1


def test_censoring_keeps_resolved_events_and_masks_late_marks():
    path = np.full(110, 6.)
    targets, events = label_path(path, 0., -1., 1.)
    assert (targets[1:,0] == -1).all()
    assert events[0] == 2 and events[1] == 2
    assert events[2] == -1


def test_decimal_half_tick_equal_to_threshold_counts_as_a_touch():
    origin = 4500.1
    targets, _ = label_path(np.full(300, 4500.7), origin, 4499.9, 4500.5)
    assert targets[1, 1] == 2
    assert targets[1, 0] == 7


def test_an_endpoint_beyond_the_level_implies_a_visit_by_that_and_later_deadlines():
    hit = np.zeros((1,6,6))
    hit[:,:,0] = 1
    end = np.zeros((1,6,11))
    end[:,:,5] = 1
    end[0,2,5] = 0
    end[0,2,0], end[0,2,-1] = .3, .7
    for upper, expected in ((True,.7),(False,.3)):
        mass = monotone_excursion(hit,end,upper)
        np.testing.assert_allclose(mass[0,:2,-1],0)
        np.testing.assert_allclose(mass[0,2:,-1],expected)
        np.testing.assert_allclose(mass.sum(axis=-1),1)


def test_narrow_future_window_can_contract_after_early_excursion():
    path = np.zeros(5400)
    path[:35] = -4.
    _, events = label_path(path, 0., -1., 1.)
    assert events[0] == 0 and events[2] == 0


def test_sibling_can_flatten_during_cancel_flight_only():
    bid = ("fill", 500, "through", 2)
    assert settle_entry(bid, ("fill", 575, "behind", 1), 100)[0] == "both"
    assert settle_entry(bid, ("fill", 601, "behind", 1), 100)[:2] == ("single", 1)
    assert settle_entry(bid, ("unknown", 550, "gap", 0), 100)[0] == "unknown"


def test_stop_prices_the_quote_after_latency():
    sec = 10**9
    times = np.array([0,sec,2*sec,2*sec+100_000_000,3*sec])
    marks = np.array([100,100,99.5,99.3,99.2])
    outcome, t, px = market_exit(times, marks, 0, 99.5, 101, 1, 3*sec, 100_000_000)
    assert (outcome,t,px) == ("stop",times[3],99.3)


def test_unknown_game_reserves_remainder_of_day():
    active=np.ones(5,dtype=bool)
    status=schedule(np.array([1,1,1,1,2]), np.array([1,2,5,7,10]),
                    np.array([3,4,6,9,12]), np.array([1.,2.,np.nan,1.,-1.]),active)
    assert list(status)==[1,2,3,4,1]
