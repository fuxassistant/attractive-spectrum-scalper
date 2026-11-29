import numpy as np

from experiments.poi_stop_evidence.models import choose, fit_thresholds, realized


def test_threshold_is_strict_and_wait_does_not_need_counterfactual_execution():
    choice = choose([0.125, 0.2, -1], [0, 0.2, 0.4], 0.125)
    np.testing.assert_array_equal(choice, [0, 1, -1])
    np.testing.assert_equal(realized(choice, [np.nan, np.nan, 4], [np.nan, 7, -1]),
                            [0, np.nan, -1])


def test_threshold_uses_only_comparable_cash_and_calibration_scores_for_probe():
    thresholds = fit_thresholds(np.array([1.0, 0.22, -1.0, 2.0]),
                                np.array([-1., -1., -1., 1.]),
                                np.array([-2., -1., 1., 1000.]),
                                np.array([0., 0., 0., np.nan]))
    assert np.isinf(thresholds["calibrated"])
    assert thresholds["zero"] == 0.0
    assert thresholds["probe"] == np.quantile([1., 0.22, -1., 2.], .80)
