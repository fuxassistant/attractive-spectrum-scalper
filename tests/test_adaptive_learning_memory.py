"""Causal source selection and explicit previous/current venue-day semantics."""
import numpy as np
import pandas as pd
import pytest

from experiments.adaptive_learning_v1.memory import SessionHistory


NS = 1_000_000_000


def row(ident, stamp, *, episode=None, day=None, split="validation", known=True,
        excluded=False, symbol="GCQ6", **extra):
    t = int(pd.Timestamp(stamp, tz="UTC").value)
    return dict(origin_id=ident, episode_id=episode or ident, t_ns=t,
                release_ns=t + 300 * NS, ordinary_session_date=day or stamp[:10],
                split=split, known=known, excluded_main=excluded, symbol=symbol,
                horizon=300, **extra)


def frame(*rows):
    return pd.DataFrame(rows).reset_index(drop=True)


def stamp(value):
    return int(pd.Timestamp(value, tz="UTC").value)


def history(f, day="2026-07-14", time="2026-07-14 12:00", window="both"):
    return SessionHistory(f).history(stamp(time), day, window)


def test_strict_full_horizon_maturity():
    f = frame(row("a", "2026-07-14 08:00"), row("b", "2026-07-14 08:04"))
    mem = SessionHistory(f)
    exact = mem.history(stamp("2026-07-14 08:05"), "2026-07-14", "current")
    assert len(exact["indices"]) == 0
    after = mem.history(stamp("2026-07-14 08:05") + 1, "2026-07-14", "current")
    np.testing.assert_array_equal(after["indices"], [0])
    assert after["max_feedback_ns"] < stamp("2026-07-14 08:05") + 1


def test_three_windows_share_sources_but_have_distinct_membership():
    f = frame(row("p", "2026-07-13 08:00"), row("c", "2026-07-14 08:00"),
              row("future", "2026-07-14 13:00"))
    for window, expected in (("previous", [0]), ("current", [1]), ("both", [0, 1])):
        r = history(f, window=window)
        np.testing.assert_array_equal(r["indices"], expected)
        assert r["available_n_previous"] == r["available_n_current"] == 1
        assert r["weight_sum"] == r["effective_n"] == len(expected)
        assert r["reset_reason"] == "NONE"
        assert r["previous_day"] == "2026-07-13"


def test_poison_future_outcomes_cannot_change_current_buffer():
    f = frame(row("p", "2026-07-13 08:00", state_index=1),
              row("c", "2026-07-14 08:00", state_index=2),
              row("future", "2026-07-14 13:00", known=False, state_index=-1))
    before = history(f)
    f.loc[2, ["known", "state_index"]] = [True, 72]
    f["irrelevant_future_feature"] = [999, -999, np.inf]
    after = history(f)
    for key in before:
        np.testing.assert_equal(after[key], before[key])


def test_future_phases_cannot_reweight_or_replace_first_issued_episode():
    a = row("drive", "2026-07-14 08:00", episode="episode")
    initial = history(frame(a), window="current")
    extended = history(frame(a, row("counter", "2026-07-14 13:00", episode="episode")), window="current")
    np.testing.assert_equal(initial["weights"], extended["weights"])
    np.testing.assert_equal(initial["indices"], extended["indices"])
    assert extended["n_current"] == 1


def test_unknown_first_issue_does_not_select_later_known_phase():
    f = frame(row("drive", "2026-07-14 08:00", episode="episode", known=False),
              row("counter", "2026-07-14 08:10", episode="episode", known=True))
    assert history(f)["n_current"] == 0


def test_equal_issue_ties_have_stable_identifier_selection():
    rows = [row("z", "2026-07-14 08:00", episode="e"),
            row("a", "2026-07-14 08:00", episode="e"),
            row("b", "2026-07-14 08:00")]
    selected = []
    for order in (rows, rows[::-1]):
        f = frame(*order)
        r = history(f)
        selected.append(f.origin_id.iloc[r["indices"]].tolist())
    assert selected == [["a", "b"], ["a", "b"]]


def test_only_out_of_training_known_unexcluded_feedback_is_admitted():
    f = frame(row("train", "2026-07-13 08:00", split="train"),
              row("current_known", "2026-07-14 08:00", split="test"),
              row("unknown", "2026-07-14 08:10", known=False),
              row("other", "2026-07-14 08:20", split="other"))
    r = history(f)
    np.testing.assert_array_equal(r["indices"], [1])
    assert r["previous_day"] == "2026-07-13"
    assert r["n_previous"] == 0


def test_cold_start_and_new_current_day_have_frozen_empty_support():
    f = frame(row("train", "2026-07-13 08:00", split="train"),
              row("current", "2026-07-14 08:00"))
    r = history(f, time="2026-07-14 08:00")
    assert r["weight_sum"] == r["effective_n"] == 0
    assert r["max_feedback_ns"] == -1
    r = history(f, day="2026-07-13", time="2026-07-13 12:00")
    assert r["reset_reason"] == "FIRST_OBSERVED_DAY"


def test_weekend_transfers_but_missing_ordinary_weekday_does_not():
    friday = row("fri", "2026-07-10 08:00")
    monday = row("mon", "2026-07-13 08:00")
    r = history(frame(friday, monday), day="2026-07-13", time="2026-07-13 12:00")
    assert r["previous_day"] == "2026-07-10"
    assert r["n_previous"] == 1
    r = history(frame(friday, row("tue", "2026-07-14 08:00")))
    assert r["previous_day"] is None
    assert r["reset_reason"] == "MISSING_PREVIOUS_WEEKDAY"
    assert r["previous_candidate_day"] == "2026-07-10"


def test_excluded_holiday_blocks_transfer_and_cannot_supply_feedback():
    f = frame(row("thu", "2026-07-02 08:00"),
              row("fri", "2026-07-03 08:00", excluded=True),
              row("mon", "2026-07-06 08:00"))
    r = history(f, day="2026-07-06", time="2026-07-06 12:00")
    assert r["reset_reason"] == "EXCLUDED_PREVIOUS_DAY"
    assert r["n_previous"] == 0
    r = history(f, day="2026-07-03", time="2026-07-03 12:00")
    assert r["reset_reason"] == "EXCLUDED_CURRENT_DAY"
    assert not len(r["indices"])


def test_contract_change_resets_even_on_adjacent_dates():
    f = frame(row("p", "2026-07-13 08:00"),
              row("c", "2026-07-14 08:00", symbol="GCZ6"))
    r = history(f)
    assert r["reset_reason"] == "CONTRACT_CHANGE"
    assert r["previous_day"] is None
    np.testing.assert_array_equal(r["indices"], [1])


def test_session_date_not_file_date_owns_feedback():
    # Sunday evening belongs to Monday's venue session, including winter UTC.
    f = frame(row("sun_evening", "2026-11-01 23:30", day="2026-11-02", date="2026-11-01"),
              row("mon", "2026-11-02 08:00", date="2026-11-02"),
              row("tue", "2026-11-03 08:00", date="2026-11-03"))
    r = history(f, day="2026-11-03", time="2026-11-03 12:00", window="previous")
    np.testing.assert_array_equal(r["indices"], [0, 1])
    assert r["n_previous"] == 2


@pytest.mark.parametrize("n_current,previous_weight", [(0, 1.), (64, .5), (128, 0.), (129, 0.)])
def test_handover_counts_weights_and_effective_sample_size(n_current, previous_weight):
    rows = [row(f"p{i}", "2026-07-13 08:00") for i in range(80)]
    rows += [row(f"c{i}", "2026-07-14 08:00") for i in range(n_current)]
    rows += [row("query", "2026-07-14 13:00")]
    r = history(frame(*rows), window="handover")
    assert r["n_previous"] == 80 and r["n_current"] == n_current
    assert r["previous_weight"] == previous_weight
    assert r["weighted_n_previous"] == 80 * previous_weight
    assert r["weight_sum"] == 80 * previous_weight + n_current
    assert len(r["indices"]) == (80 if previous_weight > 0 else 0) + n_current
    expected_ess = r["weight_sum"] ** 2 / (80 * previous_weight ** 2 + n_current)
    assert r["effective_n"] == pytest.approx(expected_ess)


def test_expired_older_day_not_retained_and_previous_is_static_within_day():
    f = frame(row("old", "2026-07-10 08:00"), row("p", "2026-07-13 08:00"),
              row("c", "2026-07-14 08:00"), row("later", "2026-07-14 13:00"))
    early = history(f, time="2026-07-14 07:00", window="previous")
    late = history(f, time="2026-07-14 16:00", window="previous")
    np.testing.assert_equal(early["indices"], [1])
    np.testing.assert_equal(early["indices"], late["indices"])
    np.testing.assert_equal(early["weights"], late["weights"])


def test_returned_arrays_cannot_mutate_memory():
    f = frame(row("a", "2026-07-14 08:00"))
    mem = SessionHistory(f)
    a = mem.history(stamp("2026-07-14 12:00"), "2026-07-14", "both")
    a["indices"][:] = 100
    f.loc[0, "known"] = False
    b = mem.history(stamp("2026-07-14 12:00"), "2026-07-14", "both")
    np.testing.assert_array_equal(b["indices"], [0])


@pytest.mark.parametrize("bad", [1.0, True, np.nan, 2 ** 63, -(2 ** 63) - 1])
def test_invalid_query_clocks_rejected(bad):
    mem = SessionHistory(frame(row("a", "2026-07-14 08:00")))
    with pytest.raises((TypeError, ValueError)):
        mem.history(bad, "2026-07-14", "both")


@pytest.mark.parametrize("column", ["t_ns", "release_ns"])
def test_float_source_clocks_rejected_even_if_numerically_integral(column):
    f = frame(row("a", "2026-07-14 08:00"))
    f[column] = f[column].astype(float)
    with pytest.raises(TypeError, match="integer"):
        SessionHistory(f)


def test_source_shape_and_maturity_contracts_rejected():
    a = row("a", "2026-07-14 08:00")
    with pytest.raises(ValueError, match="one row per origin"):
        SessionHistory(frame(a, a))
    f = frame(a)
    f.index = [5]
    with pytest.raises(ValueError, match="reset positional"):
        SessionHistory(f)
    f = frame(a)
    f.loc[0, "release_ns"] += 1
    with pytest.raises(ValueError, match="full H300"):
        SessionHistory(f)
    with pytest.raises(ValueError, match="multiple contracts"):
        SessionHistory(frame(a, row("b", "2026-07-14 09:00", symbol="GCZ6")))


def test_invalid_window_and_unseen_day_rejected():
    mem = SessionHistory(frame(row("a", "2026-07-14 08:00")))
    with pytest.raises(ValueError, match="Unknown memory window"):
        mem.history(stamp("2026-07-14 12:00"), "2026-07-14", "unbounded")
    with pytest.raises(ValueError, match="absent"):
        mem.history(stamp("2026-07-15 12:00"), "2026-07-15", "both")
