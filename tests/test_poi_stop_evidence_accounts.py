import numpy as np
import pandas as pd
import pytest

from experiments.poi_stop_evidence.accounts import align_choices, ceiling, shared_days


def test_choices_require_every_public_clock_even_when_an_outcome_is_unknown():
    states = pd.DataFrame({"episode_id": ["a", "b", "c"], "decision_ns": [10, -1, 50],
                           "signal": ["reclaim", "not_applicable", "acceptance"]})
    scores = pd.DataFrame({"episode_id": ["c", "a"], "decision_ns": [50, 10], "choice": [-1, 0]})
    np.testing.assert_array_equal(align_choices(states, scores), [0, 0, -1])
    with pytest.raises(ValueError):
        align_choices(states, scores.iloc[:1])
    with pytest.raises(ValueError):
        align_choices(states, scores.assign(decision_ns=[49, 10]))


def test_common_days_remove_whole_day_if_either_policy_was_censored():
    a = pd.DataFrame({"date": ["x", "x", "y", "z"], "complete": [True, True, True, False]})
    b = pd.DataFrame({"date": ["x", "x", "y", "z"], "complete": [False, False, True, True]})
    assert shared_days([a, b]) == {"y"}


def test_clairvoyant_diagnostic_excludes_censored_arms_and_can_stay_flat():
    a = pd.Series([0.5, -1., np.nan, -1.])
    b = pd.Series([-1., 1.5, 6., -2.])
    known, cash = ceiling(a, b)
    assert known.tolist() == [True, True, False, True]
    assert cash.tolist() == [0.5, 1.5, 0.]
