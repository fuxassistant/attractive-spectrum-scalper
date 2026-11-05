from datetime import datetime, timezone
import math

import numpy as np
import pytest

from experiments.relative_episode_v1.schedule import BUCKETS, clock_features


def ns(iso):
    return int(datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp()) * 1_000_000_000


@pytest.mark.parametrize("stamp,expected", [
    ("2026-08-23T21:59:59", False),  # Sunday before 18 ET.
    ("2026-08-23T22:00:00", True),
    ("2026-08-24T20:59:59", True),
    ("2026-08-24T21:00:00", False),
    ("2026-08-24T21:59:59", False),
    ("2026-08-24T22:00:00", True),
    ("2026-08-28T20:59:59", True),
    ("2026-08-28T21:00:00", False),
    ("2026-08-28T22:00:00", False),  # Friday has no evening session.
    ("2026-08-29T12:00:00", False),
])
def test_ordinary_week_boundaries(stamp, expected):
    f = clock_features(ns(stamp))
    assert f["ordinary_open"] is expected
    assert f["schedule_status"] == "ORDINARY_RULE_ONLY"
    if not expected:
        assert math.isnan(f["x_clock_since_open_minutes"])
        assert math.isnan(f["x_clock_to_break_minutes"])
        assert f["ordinary_session_date"] is None


@pytest.mark.parametrize("stamp,expected", [
    ("2026-03-08T21:59:59", False),
    ("2026-03-08T22:00:00", True),  # US summer time begins.
    ("2026-11-01T22:59:59", False),
    ("2026-11-01T23:00:00", True),  # US standard time resumes.
])
def test_dst_sunday_open(stamp, expected):
    f = clock_features(ns(stamp))
    assert f["ordinary_open"] is expected
    if expected:
        assert f["x_clock_since_open_minutes"] == 0
        assert f["x_clock_to_break_minutes"] == 23 * 60


def test_london_and_new_york_change_dst_independently():
    # Between the US and UK spring switches, 12 UTC is 08 NY and 12 London.
    f = clock_features(ns("2026-03-20T12:00:00"))
    assert f["clock_time_ny"].endswith("08:00:00-04:00")
    assert f["clock_time_london"].endswith("12:00:00+00:00")
    after = clock_features(ns("2026-03-30T12:00:00"))
    assert after["clock_time_london"].endswith("13:00:00+01:00")
    assert after["x_clock_ny_sin"] == f["x_clock_ny_sin"]
    assert after["x_clock_london_sin"] != f["x_clock_london_sin"]


@pytest.mark.parametrize("stamp,bucket", [
    ("2026-08-24T11:59:59", "overnight"),
    ("2026-08-24T12:00:00", "morning"),
    ("2026-08-24T16:00:00", "midday"),
    ("2026-08-24T21:00:00", "break"),
    ("2026-08-24T22:00:00", "evening"),
])
def test_bucket_is_clock_descriptor(stamp, bucket):
    f = clock_features(ns(stamp))
    assert f["clock_bucket"] == bucket
    assert f["x_clock_bucket_" + bucket] == 1
    assert sum(f["x_clock_bucket_" + name] for name in BUCKETS) == 1
    assert "NOT_OBSERVED_REGIME" in f["clock_bucket_semantics"]


def test_holiday_flag_does_not_invent_verified_early_close():
    f = clock_features(ns("2026-07-03T18:00:00"))
    assert f["ordinary_open"] is True  # Ordinary template only.
    assert f["calendar_exception"] == "INDEPENDENCE_DAY_OBSERVED"
    assert f["schedule_status"] == "HOLIDAY_HOURS_UNVERIFIED"
    assert f["x_clock_calendar_exception"] == 1
    assert "INDEPENDENT_OF_CLOCK" in f["source_coverage_semantics"]
    evening = clock_features(ns("2026-07-02T22:00:00"))
    assert evening["ordinary_session_date"] == "2026-07-03"
    assert evening["schedule_status"] == "HOLIDAY_HOURS_UNVERIFIED"


def test_integer_clock_and_fractional_minute_preserved():
    clock = np.int64(ns("2026-08-23T22:00:00") + 123_456_789)
    f = clock_features(clock)
    assert f["clock_ns"] == int(clock)
    assert f["ordinary_session_date"] == "2026-08-24"
    assert f["x_clock_since_open_minutes"] == pytest.approx(0.123456789 / 60)
    assert f["x_clock_since_open_minutes"] + f["x_clock_to_break_minutes"] == pytest.approx(1380)


@pytest.mark.parametrize("bad", [True, False, 1.0, "1787529600000000000", None])
def test_noninteger_clock_rejected(bad):
    with pytest.raises(TypeError):
        clock_features(bad)


@pytest.mark.parametrize("bad", [-(1 << 63) - 1, 1 << 63])
def test_int64_range_enforced(bad):
    with pytest.raises(ValueError):
        clock_features(bad)
