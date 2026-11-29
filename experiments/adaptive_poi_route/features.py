"""Decision-time observations from native GC BBO. Prices are USD per ounce.

The caller supplies one UTC date and contract in the format of brick_risk_player.tape.
UTC-day change starts at the first supported quote within 15 s of midnight.
London change uses the prevailing quote at the scheduled open. Both references
expire on a segment reset. Elapsed minutes are clock time. ATR is the mean true
range of the last 20 *completed* UTC minutes of midpoint observations.
"""
import numpy as np

from spectrum.features.renko import _crossings


NS = 1_000_000_000
MINUTE = 60 * NS
MAX_QUOTE_AGE = 15 * NS
FEATURE_NAMES = (
    "x_utc_complete", "x_utc_change_usd", "x_utc_change_atr", "x_utc_range_usd", "x_utc_range_atr",
    "x_london_complete", "x_london_change_usd", "x_london_change_atr", "x_london_range_usd",
    "x_london_elapsed_min", "x_atr20_usd", "x_range5_usd", "x_move5_usd", "x_abs_move5_usd",
    "x_efficiency5", "x_spread_usd", "x_spread_churn_s", "x_mid_turns_min", "x_dwell5_s",
    "x_renko2_bodies_5m", "x_renko2_net_5m", "x_renko2_side", "x_renko2_age_s",
    "x_poi_distance_usd", "x_poi_distance_atr", "x_poi_age_min",
)


def _ratio(value: float, scale: float) -> float:
    return float(value / scale) if scale > 0 else np.nan


class QuoteContext:
    def __init__(self, raw: np.ndarray, t: np.ndarray, b: np.ndarray, a: np.ndarray,
                 seg: np.ndarray, *, day_start_ns: int, london_open_ns: int) -> None:
        self.raw, self.t, self.seg = raw, t, seg
        # One unit of (best bid + best ask) represents 0.05 USD of midpoint.
        units = b.astype(np.int64) + a
        self.mid = units / 20.
        self.spread_ticks = a - b
        self.changes = np.r_[0, np.cumsum(np.diff(self.spread_ticks) != 0)]
        self.day_start = day_start_ns
        self.london_open = london_open_ns
        first = int(t.searchsorted(day_start_ns))
        early = int(t.searchsorted(day_start_ns + MAX_QUOTE_AGE, side="right"))
        valid = np.flatnonzero(seg[first:early] >= 0)
        self.utc_ref = first + int(valid[0]) if len(valid) else -1
        self.london_ref = self._index(london_open_ns)
        self._atr_cache: dict[int, float] = {}

        self.bricks: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        bounds = np.r_[0, np.flatnonzero(np.diff(seg)) + 1, len(seg)]
        for start, end in zip(bounds[:-1], bounds[1:]):
            if start == end or seg[start] < 0:
                continue
            prints = np.asarray(_crossings(units[start:end], 40, 2), dtype=np.int64)[:-1]
            # The last measurement is the incomplete remainder. Only completed
            # rows carry a publication time and may be queried by the actor.
            self.bricks[int(seg[start])] = (
                t[start + prints[:, 0]], prints[:, 3], prints[:, 5],
            )

    def _index(self, stamp: int) -> int:
        i = int(self.t.searchsorted(stamp, side="right")) - 1
        j = int(self.raw.searchsorted(stamp, side="right")) - 1
        if i < 0 or j < 0 or stamp - self.raw[j] > MAX_QUOTE_AGE or self.seg[i] < 0:
            return -1
        return i

    def _atr(self, now: int, segment: int) -> float:
        end = now // MINUTE * MINUTE
        close = self._index(end - 1)
        if close < 0 or self.seg[close] != segment:
            return np.nan
        if end not in self._atr_cache:
            left = end - 20 * MINUTE
            opening = self._index(left - 1)
            atr = np.nan
            if opening >= 0 and self.seg[opening] == segment:
                edges = self.t.searchsorted(np.arange(left, end + 1, MINUTE))
                # Include the prevailing previous close for each bar's true range.
                spans = [np.ptp(self.mid[i-1:j]) for i, j in zip(edges[:-1], edges[1:])]
                atr = float(np.mean(spans))
            self._atr_cache[end] = atr
        return self._atr_cache[end]

    def at(self, decision_ns: int, side: int, poi_price: float | None = None,
           poi_published_ns: int | None = None) -> dict[str, float]:
        if side not in (-1, 1):
            raise ValueError("side must be -1 or +1")
        result = dict.fromkeys(FEATURE_NAMES, np.nan)
        result.update(x_utc_complete=0., x_london_complete=0.)
        now = int(decision_ns)
        i = self._index(now)
        if i < 0 or not self.day_start <= now < self.day_start + 1440 * MINUTE:
            return result
        seg = int(self.seg[i])
        price = self.mid[i]
        atr = self._atr(now, seg)
        result.update(x_london_elapsed_min=(now - self.london_open)/MINUTE,
                      x_spread_usd=self.spread_ticks[i]/10., x_atr20_usd=atr)
        for prefix, ref, publication in (("x_utc", self.utc_ref, self.day_start),
                                         ("x_london", self.london_ref, self.london_open)):
            if now >= publication and 0 <= ref <= i and self.seg[ref] == seg:
                change = float(price - self.mid[ref])
                width = float(np.ptp(self.mid[ref:i+1]))
                result[prefix + "_complete"] = 1.
                result[prefix + "_change_usd"] = change
                result[prefix + "_change_atr"] = _ratio(change, atr)
                result[prefix + "_range_usd"] = width
                if prefix == "x_utc":
                    result["x_utc_range_atr"] = _ratio(width, atr)
        if (poi_price is not None and np.isfinite(poi_price) and poi_published_ns is not None
                and 0 <= poi_published_ns <= now):
            distance = float(side * (poi_price - price))
            result.update(x_poi_age_min=(now - poi_published_ns)/MINUTE,
                          x_poi_distance_atr=_ratio(distance, atr), x_poi_distance_usd=distance)

        start = now - 5 * MINUTE
        j = self._index(start)
        if j < 0 or self.seg[j] != seg:
            return result
        second_clock = now - np.arange(300, -1, -1, dtype=np.int64) * NS
        indices = self.t.searchsorted(second_clock, side="right") - 1
        snapshots = self.mid[indices]
        delta = float(price - self.mid[j])
        steps = np.diff(snapshots)
        nonzero = steps[steps != 0.]
        result.update(x_range5_usd=float(np.ptp(self.mid[j:i+1])), x_move5_usd=delta,
                      x_abs_move5_usd=abs(delta), x_efficiency5=_ratio(abs(delta), np.abs(steps).sum()),
                      x_spread_churn_s=(self.changes[i] - self.changes[j])/300.,
                      x_mid_turns_min=np.count_nonzero(nonzero[:-1] * nonzero[1:] < 0)/5.,
                      x_dwell5_s=float(np.count_nonzero(np.abs(snapshots[1:] - price) <= .50000001)))
        clocks, signs, sizes = self.bricks[seg]
        l, r = clocks.searchsorted([start, now], side="right")
        result["x_renko2_bodies_5m"] = float(sizes[l:r].sum())
        result["x_renko2_net_5m"] = float(np.dot(sizes[l:r], signs[l:r]))
        if r:
            result.update(x_renko2_side=float(signs[r-1]), x_renko2_age_s=(now - clocks[r-1])/NS)
        return result
