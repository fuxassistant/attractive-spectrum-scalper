import numpy as np
import pandas as pd

from experiments.poi_selfcrit_90.learn import (
    LABELS, clock_surprise, forecast_blocks, probabilities, sequence_arrays,
)


def test_chronological_validation_never_uses_present_or_future_day():
    frame = pd.DataFrame({"date": np.repeat(range(72), 3),
                          "split": np.repeat(["train"] * 65 + ["cal"] * 7, 3)})
    validation_seen = []
    for train, valid in forecast_blocks(frame, warmup=20):
        assert frame.loc[train, "date"].max() < frame.loc[valid, "date"].min()
        validation_seen.extend(frame.index[valid])
    assert sorted(validation_seen) == frame.index[frame.date >= 20].tolist()


def test_expected_response_uses_only_past_observations_at_same_clock():
    past = pd.DataFrame({"lag_min": [0, 0, 3, 3], "p0_continue": [.6] * 4,
                         "d_test": [0, 0, 1, 3]})
    held = pd.DataFrame({"lag_min": [3, 3, 0], "p0_continue": [.6] * 3,
                         "d_test": [0, 50, 0]})
    result = clock_surprise(past, held, ["d_test"])
    np.testing.assert_allclose(result["surprise_d_test"], [-2, 48, 0])


def test_padded_sequences_keep_episode_boundaries_and_order():
    frame = pd.DataFrame({"episode_id": ["a", "b", "a"], "lag_min": [0, 0, 3]})
    xx, indices = sequence_arrays(frame, np.array([[11], [20], [12]], dtype="float32"))
    assert indices.tolist() == [[0, 2], [1, -1]]
    np.testing.assert_array_equal(xx[:, :, 0], [[11, 12], [20, 0]])


def test_missing_rare_class_keeps_three_label_probability_order():
    class NoTimeout:
        classes_ = np.array([1, 0])

        @staticmethod
        def predict_proba(x):
            return np.tile([.3, .7], (len(x), 1))

    p = probabilities(NoTimeout(), pd.DataFrame({"x": [1]}))
    assert LABELS == ["CONTINUE", "RETURN", "TIMEOUT"]
    np.testing.assert_allclose(p[0, :2], [.7, .3], rtol=1e-5)
    np.testing.assert_allclose(p.sum(), 1)
