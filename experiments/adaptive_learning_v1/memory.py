"""Causal, bounded feedback memory for the frozen H300 episode experiment.

``market_day`` is the venue-session closing date already attached to each row.
The source contains only an observed intraday slice, not complete sessions.  The
continuity rule below knows weekdays and explicit exclusions in the frame; it
does not claim to implement a historical exchange holiday calendar.
"""
from __future__ import annotations

from datetime import date, timedelta
from numbers import Integral

import numpy as np
import pandas as pd


NS = 1_000_000_000
WINDOWS = frozenset(("previous", "current", "both", "handover"))
REQUIRED = (
    "ordinary_session_date", "symbol", "t_ns", "release_ns", "origin_id",
    "episode_id", "split", "known", "excluded_main",
)


def _clock(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer UTC nanosecond clock")
    value = int(value)
    if not -(1 << 63) <= value < (1 << 63):
        raise ValueError(f"{name} must fit signed int64")
    return value


def _day(value):
    if not isinstance(value, str):
        raise TypeError("market_day must be an ISO date string")
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("market_day must use YYYY-MM-DD")
    if parsed.weekday() >= 5:
        raise ValueError("ordinary venue closing date must be a weekday")
    return parsed


def _previous_weekday(day):
    candidate = day - timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate.isoformat()


class SessionHistory:
    """Index first-issued episode feedback, returning original row positions.

    The caller supplies one H300 row per origin and a reset integer index.
    First-issued selection is performed before looking at validity or outcome:
    a later known COUNTER row cannot replace an unknown earlier DRIVE row.
    Returned buffers include only validation/test forecasts with known, mature
    labels. Training forecasts are in-sample and are never admitted.

    This class does not remove the query episode from a buffer. The runner must
    use the frozen forecast if that episode is already represented in fitted
    support; that is a separate admission rule from memory construction.
    """

    def __init__(self, frame: pd.DataFrame):
        missing = set(REQUIRED) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing memory columns: {sorted(missing)}")
        if not frame.index.equals(pd.RangeIndex(len(frame))):
            raise ValueError("Memory input must have a reset positional index")
        if frame.empty:
            raise ValueError("Memory input cannot be empty")
        f = frame.loc[:, REQUIRED].copy(deep=True)
        for name in ("t_ns", "release_ns"):
            f[name] = np.array([_clock(v, name) for v in f[name]], dtype=np.int64)
        if np.any(f.release_ns.to_numpy() <= f.t_ns.to_numpy()):
            raise ValueError("Feedback release must be after issuance")
        if any(int(r) - int(t) != 300 * NS for t, r in zip(f.t_ns, f.release_ns)):
            raise ValueError("SessionHistory requires full H300 maturity")
        if "horizon" in frame and any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or int(v) != 300
            for v in frame.horizon
        ):
            raise ValueError("SessionHistory accepts only H300 rows")
        for name in ("origin_id", "episode_id", "symbol", "split"):
            if any(not isinstance(v, str) or not v for v in f[name]):
                raise ValueError(f"{name} must contain nonempty strings")
        if f.origin_id.duplicated().any():
            raise ValueError("Expected one row per origin")
        for name in ("known", "excluded_main"):
            if any(not isinstance(v, (bool, np.bool_)) for v in f[name]):
                raise TypeError(f"{name} must be boolean")
        f["market_day"] = f.ordinary_session_date
        days = sorted(f.market_day.unique())
        parsed_days = {d: _day(d) for d in days}
        for field in ("market_day", "symbol"):
            if (f.groupby("episode_id")[field].nunique() != 1).any():
                raise ValueError(f"An episode cannot cross {field}")
        self._days = {}
        for i, day in enumerate(days):
            group = f.loc[f.market_day.eq(day)]
            if group.symbol.nunique() != 1:
                raise ValueError("One market day cannot contain multiple contracts")
            if group.excluded_main.nunique() != 1:
                raise ValueError("Exclusion must be consistent within market day")
            self._days[day] = dict(
                symbol=group.symbol.iloc[0], excluded=bool(group.excluded_main.iloc[0]),
                expected_previous=_previous_weekday(parsed_days[day]),
                candidate_previous=days[i - 1] if i else None,
            )
        self._previous = {}
        self._reason = {}
        for day, info in self._days.items():
            expected = info["expected_previous"]
            reason = "NONE"
            if info["excluded"]:
                reason = "EXCLUDED_CURRENT_DAY"
            elif expected not in self._days:
                reason = ("FIRST_OBSERVED_DAY" if info["candidate_previous"] is None
                          else "MISSING_PREVIOUS_WEEKDAY")
            elif self._days[expected]["excluded"]:
                reason = "EXCLUDED_PREVIOUS_DAY"
            elif self._days[expected]["symbol"] != info["symbol"]:
                reason = "CONTRACT_CHANGE"
            self._reason[day] = reason
            self._previous[day] = expected if reason == "NONE" else None

        # Stable tie-breaking uses identifiers available at the common issue
        # time. No label, maturity, phase completion or later row count enters.
        first = f.sort_values(["t_ns", "origin_id"], kind="stable").drop_duplicates("episode_id")
        eligible = first.split.isin(("validation", "test")) & first.known & ~first.excluded_main
        first = first.loc[eligible]
        self._indices = {d: first.index[first.market_day.eq(d)].to_numpy(np.int64) for d in days}
        self._release = f.release_ns.to_numpy(np.int64, copy=True)

    def history(self, asof_ns: int, market_day: str, window: str) -> dict:
        """Return eligible feedback and fixed window weights at an issue clock.

        ``n_previous``/``n_current`` count the window's raw eligible observations
        before zero-weight removal. ``available_n_*`` expose both candidate pools
        independently of window selection. ``weighted_n_*`` are their weighted
        support; ``weight_sum`` is the effective weighted count and ``effective_n``
        is Kish effective sample size. All selected episodes have weight one,
        except previous-day episodes during handover, whose weight is
        ``max(0, 1 - available_current / 128)``.
        """
        asof_ns = _clock(asof_ns, "asof_ns")
        _day(market_day)
        if market_day not in self._days:
            raise ValueError("Query market_day is absent from the source frame")
        if window not in WINDOWS:
            raise ValueError(f"Unknown memory window: {window}")
        previous_day = self._previous[market_day]
        current = self._indices[market_day]
        current = current[self._release[current] < asof_ns]
        previous = self._indices[previous_day] if previous_day is not None else np.empty(0, dtype=np.int64)
        previous = previous[self._release[previous] < asof_ns]
        available_previous, available_current = len(previous), len(current)
        if window == "current":
            previous = np.empty(0, dtype=np.int64)
            previous_weight = 0.0
        else:
            previous_weight = max(0.0, 1.0 - available_current / 128.0) if window == "handover" else 1.0
        if window == "previous":
            current = np.empty(0, dtype=np.int64)
        n_previous, n_current = len(previous), len(current)
        indices = np.concatenate((previous, current))
        weights = np.concatenate((np.full(n_previous, previous_weight), np.ones(n_current)))
        positive = weights > 0
        indices, weights = indices[positive], weights[positive]
        weight_sum = float(weights.sum())
        effective_n = weight_sum * weight_sum / float(weights @ weights) if weight_sum else 0.0
        return dict(
            indices=indices, weights=weights,
            n_previous=n_previous, n_current=n_current,
            available_n_previous=available_previous, available_n_current=available_current,
            weighted_n_previous=float(n_previous * previous_weight),
            weighted_n_current=float(n_current),
            previous_day=previous_day,
            previous_candidate_day=self._days[market_day]["candidate_previous"],
            reset_reason=self._reason[market_day],
            max_feedback_ns=int(self._release[indices].max()) if len(indices) else -1,
            weight_sum=weight_sum, effective_n=effective_n,
            previous_weight=float(previous_weight),
        )
