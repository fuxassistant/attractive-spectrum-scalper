import numpy as np
import pandas as pd
import pytest

from experiments.amplitude_oracle_v1.episodes import (
    NS, NativeDay, _segments, load_native, make_origins,
)


def day_fixture():
    date = "2026-03-16"
    base = pd.Timestamp(date, tz="UTC").value
    t = base + np.arange(121, dtype=np.int64)*NS
    mid = np.full(len(t), 101.)
    mid[[2, 20, 32, 45]] = 100.
    mid[[10, 25, 39, 51]] = 102.
    return NativeDay(date, "TEST", base, t, mid-.05, mid+.05,
                     np.ones(len(t), dtype=int), np.zeros(len(t), dtype=int),
                     t.copy(), np.ones(len(t), dtype=bool), np.zeros(len(t), dtype=int),
                     5, "fixture", "fixture")


def origin(day):
    return make_origins(day, (60,), start_utc="00:01", end_utc="00:01").iloc[0]


def test_frozen_edges_and_iteration_count_only_use_prefix():
    day = day_fixture()
    a = origin(day)
    assert a.eligible and (a.lower, a.upper) == (100.,102.)
    assert (a.low_visits, a.high_visits, a.half_crossings, a.iterations) == (2,2,3,1)
    assert a.center_crossings == 3
    assert a.low_visit_age_s == 15 and a.high_visit_age_s == 9
    # US already on summer time, London still on winter time on March 16.
    assert a.london_local_second == 60 and a.ny_local_second == 20*3600 + 60
    day.bid[61:] = 500.
    day.ask[61:] = 510.
    pd.testing.assert_series_equal(a,origin(day))
    # Changing the observation half must not move the formation boundaries.
    day.bid[50] = 200.
    day.ask[50] = 201.
    b = origin(day)
    assert (a.lower, a.upper) == (b.lower,b.upper)
    assert b.high_shift_frac > 1


def test_unsupported_and_unformed_candidates_stay_on_grid():
    day = day_fixture()
    day.selection_ns = day.t_ns[61]
    assert origin(day).admission_reason == "CONTRACT_NOT_SELECTED"
    day.selection_ns = day.t_ns[0]
    day.segment[6] = -1
    assert origin(day).admission_reason == "UNSUPPORTED_HISTORY"
    day.segment[:] = 1
    day.bid[:] = 100.
    day.ask[:] = 100.1
    assert origin(day).admission_reason == "ZERO_WIDTH"
    day.admission_ok[60] = False
    assert origin(day).admission_reason == "ENTRY_NOT_ADMITTED"


def test_instantaneous_gap_epoch_and_duplicate_order():
    class Calendar:
        def closed(self, t):
            return t == 13*NS

    t = np.array([0, 1, 1, 2, 3, 4, 11, 12, 13, 14],dtype=np.int64)*NS
    b = np.ones(len(t))
    valid = np.ones(len(t), dtype=bool)
    valid[2] = False
    ep = np.array([0,0,0,0,1,1,1,1,1,1])
    blocks = _segments(t,b,b+1,valid,ep,5,Calendar())
    assert blocks.tolist() == [1,1,-1,2,3,3,4,4,-1,5]


def test_loader_refuses_sealed_day_before_access():
    with pytest.raises(ValueError,match="predate"):
        load_native("2026-05-01")
