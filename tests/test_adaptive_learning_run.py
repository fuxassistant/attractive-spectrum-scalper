"""Causal runner components: fixed transforms, bounded mixing and clock cuts."""
import numpy as np
import pandas as pd
import pytest

from experiments.adaptive_learning_v1.run import (
    BoundedFeatures, STRATA, mixture_weights, shuffled_context, snapshots,
)


NS = 1_000_000_000


def stamp(value):
    return int(pd.Timestamp(value, tz="UTC").value)


def context_frame():
    return pd.DataFrame({
        "scale": ["local", "local", "broad", "broad"],
        "phase": ["DRIVE", "COUNTER", "DRIVE", "COUNTER"],
        "a": [0., 2., 4., np.nan],
        "b": [np.nan, np.inf, -np.inf, np.nan],
        "c": [3., 3., 3., 3.],
    })


def test_transform_fit_uses_only_supplied_training_and_is_frozen_on_query():
    train = context_frame()
    model = BoundedFeatures().fit(train, ["a", "b", "c"])
    median, std = model.median.copy(), model.std.copy()
    np.testing.assert_array_equal(median, [2., 0., 3.])
    np.testing.assert_allclose(std, [np.sqrt(2.), 1., 1.])
    before = model.transform(train)
    query = train.copy(deep=True)
    query[["a", "b", "c"]] = [[1e150, -1e150, 100.], [np.nan, 100., -100.],
                                  [-1e150, np.inf, 0.], [100., 100., np.nan]]
    model.transform(query)
    np.testing.assert_array_equal(model.median, median)
    np.testing.assert_array_equal(model.std, std)
    np.testing.assert_array_equal(model.transform(train), before)
    # Changing later query data never refits or changes earlier query output.
    first = model.transform(query.iloc[:1])
    query.loc[1:, "a"] = -1e200
    np.testing.assert_array_equal(model.transform(query)[:1], first)


def test_transform_missing_indicators_and_phase_scale_are_explicit_and_bounded():
    train = context_frame()
    saved = train.copy(deep=True)
    model = BoundedFeatures().fit(train, ["a", "b", "c"])
    x = model.transform(train)
    assert x.shape == (4, 10)
    np.testing.assert_array_equal(x[:, :4], np.eye(4))
    np.testing.assert_array_equal(x[:, 7:], [[0, 1, 0], [0, 1, 0], [0, 1, 0], [1, 1, 0]])
    assert np.isfinite(x).all() and np.max(np.abs(x)) <= 1
    assert x[3, 4] == 0 and np.all(x[:, 5] == 0)
    assert np.all(x[:, 6] == 0)  # Constant training feature stays centered.
    pd.testing.assert_frame_equal(train, saved)
    assert model.receipt()["strata"] == STRATA
    assert model.receipt()["fit_source"] == "original training split only"


@pytest.mark.parametrize("column,value", [("scale", "unknown"), ("phase", "unknown"), ("phase", None)])
def test_transform_rejects_unknown_stratum(column, value):
    frame = context_frame()
    model = BoundedFeatures().fit(frame, ["a"])
    frame.loc[1, column] = value
    with pytest.raises(ValueError, match="Unknown scale or phase"):
        model.transform(frame)


def test_mixture_ties_uniform_and_extreme_evidence_bounded():
    uniform = mixture_weights(np.tile([2., 2., 2.], (500, 1)), np.ones(500))
    np.testing.assert_allclose(uniform, [1/3] * 3, atol=1e-15)
    extreme = mixture_weights(np.tile([0., 100., 200.], (500, 1)), np.ones(500))
    assert np.isfinite(extreme).all() and extreme.sum() == pytest.approx(1)
    assert extreme.min() >= 1/12 - 1e-15
    assert extreme.max() <= 5/6 + 1e-15
    assert extreme.max() / extreme.min() <= 10 + 1e-12
    assert extreme[0] > extreme[1]


def test_mixture_common_score_shifts_and_expert_permutation_equivariant():
    rng = np.random.default_rng(106)
    scores = rng.uniform(1, 5, (70, 3))
    weights = rng.uniform(0, 1, 70)
    before = mixture_weights(scores, weights)
    row_shift = rng.uniform(-100, 100, (70, 1))
    np.testing.assert_allclose(mixture_weights(scores + row_shift, weights), before, atol=2e-15)
    np.testing.assert_allclose(mixture_weights(scores[:, [2, 0, 1]], weights), before[[2, 0, 1]], atol=2e-15)
    np.testing.assert_allclose(mixture_weights(scores, weights * 9), before, atol=2e-15)


def test_mixture_replication_saturates_instead_of_selecting_certain_winner():
    scores = np.array([[1.0, 1.04, 1.07], [1.1, 1.13, 1.2]])
    # Above ESS 240 both the evidence cap and uniform shrinkage cap are fixed.
    a = mixture_weights(np.tile(scores, (200, 1)), np.ones(400))
    b = mixture_weights(np.tile(scores, (2000, 1)), np.ones(4000))
    np.testing.assert_allclose(a, b, atol=2e-13)
    assert a.max() < .5  # A small mean-score gap cannot become certainty.


def test_mixture_zero_weight_rows_cannot_change_preferences():
    scores = np.array([[1., 2., 3.], [3., 1., 2.]])
    w = np.array([1., 2.])
    baseline = mixture_weights(scores, w)
    expanded = np.vstack([scores, [-1e6, 1e6, 0.]])
    np.testing.assert_allclose(mixture_weights(expanded, np.r_[w, 0.]), baseline)


@pytest.mark.parametrize("scores,weights", [
    (np.ones((3, 1)), np.ones(3)),
    (np.ones((3, 3)), np.ones(2)),
    (np.ones((3, 3)), np.zeros(3)),
    (np.ones((3, 3)), np.array([1., -1., 1.])),
    (np.full((3, 3), np.nan), np.ones(3)),
    (np.ones((3, 3)), np.array([1., np.inf, 1.])),
])
def test_mixture_rejects_invalid_evidence(scores, weights):
    with pytest.raises(ValueError):
        mixture_weights(scores, weights)


def test_shuffle_keeps_context_vectors_joint_and_preserves_external_targets_prior():
    strata = list(STRATA) * 4
    frame = pd.DataFrame({
        "ordinary_session_date": ["2026-07-13"] * 8 + ["2026-07-14"] * 8,
        "scale": [s for s, _ in strata], "phase": [p for _, p in strata],
        "y": np.arange(16), "prior_at_target": np.arange(16) / 20 + .01,
    }, index=np.arange(16) * 7 + 3)
    identity = np.tile(np.eye(4), (4, 1))
    residual = np.c_[np.arange(16), np.arange(16) * 100, np.arange(16) % 2]
    x = np.c_[identity, residual]
    saved_x, saved_frame = x.copy(), frame.copy(deep=True)
    result = shuffled_context(x, frame, 176)
    np.testing.assert_array_equal(x, saved_x)
    pd.testing.assert_frame_equal(frame, saved_frame)
    np.testing.assert_array_equal(result[:, :4], x[:, :4])
    np.testing.assert_array_equal(result, shuffled_context(x, frame, 176))
    for ix in frame.reset_index(drop=True).groupby(["ordinary_session_date", "scale", "phase"]).indices.values():
        assert sorted(map(tuple, result[ix, 4:])) == sorted(map(tuple, x[ix, 4:]))
    assert not np.array_equal(result[:, 4:], x[:, 4:])
    # The missing indicator in the last column travels with its context row.
    np.testing.assert_array_equal(result[:, -1], result[:, 4].astype(int) % 2)


def test_shuffle_eligible_history_is_unchanged_by_poisoned_future_rows():
    frame = pd.DataFrame({
        "ordinary_session_date": ["2026-07-14"] * 6,
        "scale": ["local"] * 6, "phase": ["DRIVE"] * 6,
        "release_ns": [1, 2, 3, 100, 200, 300], "y": [0, 1, 2, 3, 4, 5],
    })
    x = np.c_[np.tile([1., 0., 0., 0.], (6, 1)), np.arange(6), np.arange(6) * 10]
    eligible = np.flatnonzero(frame.release_ns.to_numpy() < 50)
    result = shuffled_context(x[eligible], frame.iloc[eligible], 30)
    x[3:, 4:] = -999
    frame.loc[3:, "y"] = -999
    np.testing.assert_array_equal(shuffled_context(x[eligible], frame.iloc[eligible], 30), result)


def test_snapshots_exact_nanosecond_boundaries_and_exclusions():
    day = "2026-07-14"
    times = [stamp(f"{day} 07:00") - 1, stamp(f"{day} 07:00"),
             stamp(f"{day} 09:00") - 1, stamp(f"{day} 09:00"),
             stamp(f"{day} 11:00") - 1, stamp(f"{day} 11:00"),
             stamp(f"{day} 19:00"), stamp(f"{day} 23:59:59") + 999_999_999,
             stamp(f"{day} 09:00"), stamp(f"{day} 09:00")]
    frame = pd.DataFrame({
        "ordinary_session_date": [day] * len(times), "t_ns": np.array(times, dtype=np.int64),
        "split": ["test"] * 8 + ["train", "test"],
        "excluded_main": [False] * 9 + [True],
    })
    result = list(snapshots(frame, [7, 9, 11, 13, 15, 17, 19]))
    assert [clock for _, clock, _ in result] == [stamp(f"{day} {hour:02d}:00") for hour in [7, 9, 11, 19]]
    assert [list(ix) for _, _, ix in result] == [[1, 2], [3, 4], [5], [6, 7]]
    for _, clock, ix in result:
        assert np.all(frame.t_ns.iloc[ix].to_numpy() >= clock)
    assert len(np.concatenate([ix for _, _, ix in result])) == 7


def test_snapshot_grouping_is_ordered_by_market_day_and_omits_empty_buckets():
    frame = pd.DataFrame({
        "ordinary_session_date": ["2026-07-15", "2026-07-14", "2026-07-15"],
        "t_ns": [stamp("2026-07-15 07:05"), stamp("2026-07-14 19:05"), stamp("2026-07-15 17:05")],
        "split": ["test"] * 3, "excluded_main": [False] * 3,
    })
    result = list(snapshots(frame, [7, 9, 11, 13, 15, 17, 19]))
    assert [(day, list(ix)) for day, _, ix in result] == [
        ("2026-07-14", [1]), ("2026-07-15", [0]), ("2026-07-15", [2])]
