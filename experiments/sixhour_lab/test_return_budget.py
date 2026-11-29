import numpy as np
import pandas as pd

from . import return_risk_surface as study
from .return_budget_controls import simulate, weeks


def test_early_return_without_an_executable_mark_and_tick_equality(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "OUT", tmp_path)
    paths = pd.DataFrame(dict(split="test", bank="clock", status=["RETURN", "RETURN", "NO_RETURN", "GAP"],
                              wait_min=[.00001, 1., np.nan, np.nan],
                              mae=[np.nan, 2.-1e-12, 14., np.nan]))
    study.physical(paths)
    data = pd.read_csv(tmp_path / "surface.csv")
    at_cap = data[(data.minutes == 2.) & (data.adverse == 2.)].iloc[0]
    assert at_cap.known_path == 3 and at_cap.unknown_event == 1
    assert at_cap.successes == 0 and at_cap.conditional_missing == 1
    assert np.isclose(at_cap.prob_high, 1/3)
    unlimited = data[(data.minutes == 2.) & np.isinf(data.adverse)].iloc[0]
    assert unlimited.successes == 2 and unlimited.conditional_missing == 0


def test_one_position_and_unknown_preserve_rest_of_calendar():
    day = np.array([0, 0, 0, 1, 1, 3])
    now = np.array([1, 2, 6, 12, 16, 20])
    end = np.array([6, 9, 8, 15, 18, 25])
    cash = np.array([1., 100., 3., np.nan, 40., 2.])
    values, entries = simulate(day, now, end, cash, np.ones(6, dtype=bool), 4)
    np.testing.assert_allclose(values, [4., np.nan, 0., 2.], equal_nan=True)
    np.testing.assert_equal(entries,[2, 1, 0, 1])
    np.testing.assert_allclose(weeks(values,np.array([0,0,1,1])), [np.nan,2.], equal_nan=True)
