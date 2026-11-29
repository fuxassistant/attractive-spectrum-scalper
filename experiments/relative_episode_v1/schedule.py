"""Clock descriptors, kept separate from observed behaviour and feed coverage.

This is the ordinary GC Globex rule, not a complete historical holiday calendar.
The single registered exception is the July 3 holiday in the 47-day research
corpus. Its product-specific early-close time has not been independently verified.
An ordinary-open flag therefore never certifies that trading or data were present.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
import math
from numbers import Integral
from zoneinfo import ZoneInfo


NS = 1_000_000_000
NEW_YORK = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")
BUCKETS = ("overnight", "morning", "midday", "break", "evening")

# These URLs support the ordinary GC rule and the existence of the 2026 holiday,
# respectively. They do not turn this module into a complete holiday calendar.
SCHEDULE_SOURCES = (
    {
        "title": "CME Gold futures contract highlights",
        "url": "https://www.cmegroup.com/markets/metals/precious/gold.timeAndSales.html?videoId=6400825166112",
        "checked_on": "2026-11-05",
        "supports": "GC ordinary Globex 18:00-17:00 New York, daily 17:00-18:00 break",
    },
    {
        "title": "CME 2026 holiday and trading hours",
        "url": "https://www.cmegroup.com/trading-hours.html",
        "checked_on": "2026-11-05",
        "supports": "Independence Day exception July 3-5, 2026; exact GC early close unverified here",
    },
)


def _clock_ns(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("Clock must be an integer UTC nanosecond timestamp")
    value = int(value)
    if not -(1 << 63) <= value < (1 << 63):
        raise ValueError("Clock must fit signed int64")
    return value


def clock_features(t_ns: int) -> dict:
    """Describe a known clock without making behavioural or data-quality claims.

    Buckets are fixed New York wall-clock intervals: [00,08), [08,12),
    [12,17), [17,18), [18,24). Their names are not inferred market regimes.
    Session elapsed/remaining minutes are defined only while the ordinary
    schedule is open; closed hours carry NaN rather than invented session time.
    ``ordinary_open`` is not a holiday-adjusted exchange-open label.
    """
    t_ns = _clock_ns(t_ns)
    seconds, fractional_ns = divmod(t_ns, NS)
    utc = datetime.fromtimestamp(seconds, timezone.utc)
    ny, london = utc.astimezone(NEW_YORK), utc.astimezone(LONDON)
    fractional_minutes = fractional_ns / (60 * NS)
    ny_minutes = ny.hour * 60 + ny.minute + ny.second / 60 + fractional_minutes
    london_minutes = london.hour * 60 + london.minute + london.second / 60 + fractional_minutes
    weekday = ny.weekday()  # Monday = 0; Sunday = 6.
    ordinary_open = bool(
        (weekday in (0, 1, 2, 3, 4) and ny_minutes < 17 * 60)
        or (weekday in (6, 0, 1, 2, 3) and ny_minutes >= 18 * 60)
    )
    bucket = ("overnight" if ny_minutes < 8 * 60 else
              "morning" if ny_minutes < 12 * 60 else
              "midday" if ny_minutes < 17 * 60 else
              "break" if ny_minutes < 18 * 60 else "evening")

    since_open = to_break = math.nan
    session_date = None
    if ordinary_open:
        opening_date = ny.date() if ny.hour >= 18 else ny.date() - timedelta(days=1)
        closing_date = opening_date + timedelta(days=1)
        opened = datetime.combine(opening_date, time(18), tzinfo=NEW_YORK)
        closed = datetime.combine(closing_date, time(17), tzinfo=NEW_YORK)
        since_open = (utc - opened.astimezone(timezone.utc)).total_seconds() / 60 + fractional_minutes
        to_break = (closed.astimezone(timezone.utc) - utc).total_seconds() / 60 - fractional_minutes
        session_date = closing_date.isoformat()

    # Flag the July 3 venue session from the prior evening as well as its civil
    # date; the exact early close is deliberately not filled from feed coverage.
    holiday = session_date == "2026-07-03" or ny.date().isoformat() == "2026-07-03"
    result = {
        "x_clock_ny_sin": math.sin(2 * math.pi * ny_minutes / 1440),
        "x_clock_ny_cos": math.cos(2 * math.pi * ny_minutes / 1440),
        "x_clock_london_sin": math.sin(2 * math.pi * london_minutes / 1440),
        "x_clock_london_cos": math.cos(2 * math.pi * london_minutes / 1440),
        "x_clock_since_open_minutes": since_open,
        "x_clock_to_break_minutes": to_break,
        "x_clock_weekday": float(weekday),
        "x_clock_ordinary_open": float(ordinary_open),
        "x_clock_calendar_exception": float(holiday),
        "clock_ns": t_ns,
        "clock_time_ny": ny.isoformat(),
        "clock_time_london": london.isoformat(),
        "clock_bucket": bucket,
        "clock_bucket_semantics": "FIXED_NEW_YORK_CLOCK_BUCKET_NOT_OBSERVED_REGIME",
        "ordinary_session_date": session_date,
        "ordinary_open": ordinary_open,
        "calendar_exception": "INDEPENDENCE_DAY_OBSERVED" if holiday else "NONE_REGISTERED",
        "schedule_status": "HOLIDAY_HOURS_UNVERIFIED" if holiday else "ORDINARY_RULE_ONLY",
        "schedule_coverage": "ORDINARY_GC_RULE_PLUS_SINGLE_RESEARCH_CORPUS_EXCEPTION",
        "source_coverage_semantics": "INDEPENDENT_OF_CLOCK; REQUIRE_OBSERVED_SUPPORT_MASKS",
    }
    result.update({"x_clock_bucket_" + name: float(bucket == name) for name in BUCKETS})
    return result
