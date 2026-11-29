"""Build decision-time POI maps and native-BBO transition outcomes for GC."""
import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from spectrum.features.renko import _crossings


NS = 10**9
ROOT = Path("data/derived/full_mbo_v1")
OUT = Path("research_results/poi_renko_transitions")
BASE = ["hour_london", "hour_ny", "london_fix_min", "ny_open_min", "spread",
        "trend_sign", "trend_move", "trend_offset", "range_3m", "range_10m",
        "range_ratio", "path_eff", "target_distance", "named_target"]
CLOCK = [f"{name}_{step}" for step in (1, 2) for name in
         ("idle_s", "prints", "switches", "speed", "eff", "alignment")]
LEVEL = ["near_old", "near_new", "near_dist", "near_age", "near_stop",
         "near_dwell", "near_arrivals", "near_exit", "target_age", "target_stop",
         "target_repeats", "band_position", "band_width", "back_dist"]
FLOW = ["trade_imb", "flow_per_dollar", "book_imb", "turnover"]
PRIOR = ["prior_age_days", "prior_dist", "prior_repeats", "prior_ahead", "prior_behind"]


class LevelBook:
    def __init__(self):
        self.levels = []
        self.impulse_side = []
        self.recent = deque(maxlen=3)
        self.direction = 0
        self.confirmed = False
        self.last_close = self.last_index = None

    def print(self, index, opening, closing, direction):
        if direction != self.direction:
            if self.confirmed:
                self.levels.append((index, self.last_index, self.last_close, "stop"))
                self.impulse_side.append(self.direction)
            self.recent.clear()
            self.confirmed = False
            self.direction = direction
        self.recent.append((index, opening))
        first, origin = self.recent[0]
        if not self.confirmed and len(self.recent) == 3 and index-first <= 90:
            self.levels.append((index, first, origin, "origin"))
            self.impulse_side.append(direction)
            self.confirmed = True
        self.last_close, self.last_index = closing, index

    def snapshot(self, mid, i, sign):
        px = mid[i]
        # Keep every publication, but count repeated evidence at the same grid price.
        levels = [v for v in self.levels if v[0] >= i-7200]
        near = sorted(levels, key=lambda v: (abs(v[2]-px), -v[0]))
        ahead = [v for v in near if 2 <= (v[2]-px)*sign <= 6]
        back = [v for v in near if (v[2]-px)*sign <= -2]
        touching = [v for v in near if abs(v[2]-px) <= 1]
        old = any(i-v[0] >= 300 for v in touching)
        new = any(i-v[0] < 300 for v in touching)
        out = dict.fromkeys(LEVEL, np.nan)
        out.update(near_old=int(old), near_new=int(new), named_target=int(bool(ahead)),
                   target_distance=4., target_px=px+sign*4., target_pub_i=np.nan,
                   near_px=np.nan, near_pub_i=np.nan)
        if near:
            pub, _, level, kind = near[0]
            history = mid[max(i-179, pub):i+1]
            inside = np.abs(history-level) <= 1
            out.update(near_dist=(level-px)*sign, near_age=i-pub, near_stop=int(kind=="stop"),
                       near_dwell=inside.mean(), near_arrivals=np.sum(~inside[:-1] & inside[1:]),
                       near_exit=(history[-1]-history[0])*sign, near_px=level, near_pub_i=pub)
        if ahead:
            pub, _, level, kind = ahead[0]
            out.update(target_distance=abs(level-px)+.5, target_px=level, target_age=i-pub,
                       target_stop=int(kind=="stop"), target_pub_i=pub,
                       target_repeats=sum(v[2]==level for v in levels))
        if back:
            out["back_dist"] = abs(back[0][2]-px)
        if ahead and back:
            width = abs(ahead[0][2]-back[0][2])
            out.update(band_width=width, band_position=out["back_dist"]/width)
        return out


def race(t, bid, ask, valid, decision, anchor, sign, distance, horizon=539):
    """Symmetric tradeable barriers, single simulated unit, common exit for both actions."""
    unknown = ("censored", np.nan, np.nan, -1, -1)
    start = t.searchsorted(decision, side="right")
    if start >= len(t) or t[start]-decision > NS or not valid[start]:
        return unknown
    deadline = t[start] + horizon*NS
    timer = t.searchsorted(deadline)
    end = min(timer, len(t)-1)
    b, a = bid[start:end+1], ask[start:end+1]
    # At the deadline the pre-scheduled timer takes precedence.
    hits = np.flatnonzero(((b >= anchor+distance-1e-8) | (a <= anchor-distance+1e-8))
                          & (t[start:end+1] < deadline))
    if len(hits):
        h = hits[0]
        side = 1 if b[h] >= anchor+distance-1e-8 else -1
        label = "continue" if side == sign else "correct"
        exit_i = t.searchsorted(t[start+h], side="right")
        if exit_i >= len(t) or t[exit_i]-t[start+h] > NS:
            return unknown
    else:
        if timer >= len(t) or t[timer]-deadline > NS:
            return unknown
        exit_i = timer
        mids = (b+a)/2
        label = "consolidate" if np.ptp(mids) <= distance else "unresolved"
    if (t[exit_i]-t[start] > 540*NS or not valid[start:exit_i+1].all()
            or np.any(np.diff(t[start:exit_i+1]) > 15*NS)):
        return unknown
    long = bid[exit_i]-ask[start]
    short = bid[start]-ask[exit_i]
    follow, fade = (long, short) if sign == 1 else (short, long)
    return label, follow, fade, t[start], t[exit_i]


def renko_stream(mid, step):
    bricks = np.asarray(_crossings(np.rint(mid*NS).astype("int64"), step*NS, 2),
                        dtype="int64")[:-1]
    return bricks


def geometry(bricks, i, step, sign):
    k = np.searchsorted(bricks[:, 0], i, side="right")
    w = bricks[np.searchsorted(bricks[:, 0], i-179):k]
    dirs = w[:, 3]
    travel = np.sum(w[:, 5])
    net = np.sum(w[:, 5]*dirs)
    values = (i-bricks[k-1, 0] if k else np.nan, len(w), np.count_nonzero(np.diff(dirs)),
              step*travel/3, abs(net)/travel if travel else np.nan,
              sign*net/travel if travel else np.nan)
    return dict(zip((f"{s}_{step}" for s in ("idle_s","prints","switches","speed","eff","alignment")), values))


def segment_rows(s, slots, shift, prior_levels, prior_days):
    mid = s.mid.to_numpy()
    grids = {k: renko_stream(mid, k) for k in (1, 2)}
    book = LevelBook()
    placebo = LevelBook()
    consumed = 0
    for i in slots:
        bricks = grids[1]
        k = np.searchsorted(bricks[:, 0], i, side="right")
        for idx, op, cl, direction, _, _ in bricks[consumed:k]:
            book.print(idx, op/NS, cl/NS, direction)
            placebo.print(idx, op/NS+shift, cl/NS+shift, direction)
        consumed = k
        past, short = mid[i-599:i+1], mid[i-179:i+1]
        # Reference trend: difference of the first and last minute means in the 10m window.
        move = past[-60:].mean()-past[:60].mean()
        if abs(move) < .05:
            continue
        sign = 1 if move > 0 else -1
        snap = book.snapshot(mid, i, sign)
        shadow = placebo.snapshot(mid, i, sign)
        snap.update({f"shift_{key}":shadow[key] for key in LEVEL})
        snap.update(dict.fromkeys(PRIOR, np.nan))
        if len(prior_levels):
            distances = (prior_levels-mid[i])*sign
            nearest = distances[np.argmin(np.abs(distances))]
            ahead, behind = distances[distances>=2], -distances[distances<=-2]
            snap.update(prior_age_days=prior_days, prior_dist=nearest,
                        prior_repeats=np.count_nonzero(distances==nearest),
                        prior_ahead=ahead.min() if len(ahead) else np.nan,
                        prior_behind=behind.min() if len(behind) else np.nan)
        for key in ("near", "target"):
            j = snap.pop(f"{key}_pub_i")
            snap[f"{key}_published_ns"] = int(s.available_ns.iat[int(j)]) if np.isfinite(j) else -1
        path = np.abs(np.diff(past)).sum()
        dt = pd.Timestamp(s.available_ns.iat[i], unit="ns", tz="UTC")
        lon, ny = dt.tz_convert("Europe/London"), dt.tz_convert("America/New_York")
        lon_min, ny_min = lon.hour*60+lon.minute, ny.hour*60+ny.minute
        buy, sell = (s[c].iat[i]-s[c].iat[i-60] for c in ("c_trade_buy","c_trade_sell"))
        db, da = s.depth_bid_4.iat[i], s.depth_ask_4.iat[i]
        snap.update(segment_index=i, decision_ns=dt.value, anchor=mid[i], sign=sign, trend_sign=sign,
                    hour_london=lon_min/60, hour_ny=ny_min/60,
                    london_fix_min=min(abs(lon_min-630), abs(lon_min-900)), ny_open_min=ny_min-570,
                    spread=s.ask.iat[i]-s.bid.iat[i], trend_move=abs(move),
                    trend_offset=sign*(mid[i]-past.mean()), range_3m=np.ptp(short),
                    range_10m=np.ptp(past), range_ratio=np.ptp(short)/max(.05,np.ptp(past)),
                    path_eff=abs(past[-1]-past[0])/max(.05,path),
                    trade_imb=sign*(buy-sell)/max(1,buy+sell), turnover=buy+sell,
                    flow_per_dollar=(buy+sell)/max(.1,np.ptp(past[-60:])),
                    book_imb=sign*(db-da)/max(1,db+da), epoch=s.epoch.iat[i])
        for step, grid in grids.items():
            snap.update(geometry(grid, i, step, sign))
        yield snap


def supported_segments(s):
    valid = (s.valid & (s.bid > 0) & (s.ask >= s.bid) & (s.age_ns <= 15*NS)
             & (s.age_ns >= 0) & (s.available_ns >= s.t_ns))
    cut = (~valid | ~valid.shift(fill_value=False) | s.t_ns.diff().ne(NS)
           | s.epoch.diff().ne(0) | s.available_ns.diff().lt(0)).cumsum()
    return s[valid].groupby(cut[valid], sort=False)


def previous_levels(c):
    if not c.get("previous"):
        return np.array([]), np.nan
    cols = ["t_ns","epoch","valid","available_ns","age_ns","bid","ask","mid"]
    hist = pd.read_parquet(ROOT/"market"/c["previous"]/"seconds.parquet", columns=cols)
    hist = hist[hist.available_ns < pd.Timestamp(c["date"], tz="UTC").value]
    levels = []
    for _, window in supported_segments(hist):
        book = LevelBook()
        for idx, op, cl, direction, _, _ in renko_stream(window.mid.to_numpy(), 1):
            book.print(idx, op/NS, cl/NS, direction)
        levels.extend(v[2] for v in book.levels)
    return np.array(levels), c["prior_days"]


def build_day(c, clock="grid"):
    market = ROOT/"market"/c["key"]
    cols = ["t_ns","available_ns","epoch","valid","age_ns","mid","bid","ask",
            "depth_bid_4","depth_ask_4","c_trade_buy","c_trade_sell"]
    s = pd.read_parquet(market/"seconds.parquet", columns=cols)
    f = pd.read_parquet(Path(c["features"])/"features.parquet",
                        columns=["t_ns","available_ns","entry_allowed"])
    if not np.array_equal(s[["t_ns","available_ns"]], f[["t_ns","available_ns"]]):
        raise ValueError("Market and admission clocks differ")
    s["entry"] = f.entry_allowed
    prior_levels, prior_days = previous_levels(c)
    shift = 8 if pd.Timestamp(c["date"]).toordinal()%2 else -8
    rows = []
    last_anchor = -600*NS
    for _, window in supported_segments(s):
        if clock == "contact":
            from .contact import arrivals
            contacts = arrivals(window, last_anchor)
            slots = np.array(sorted(contacts), dtype=int)
        else:
            slots = np.flatnonzero(window.entry & (window.t_ns % (600*NS) == 0)
                                   & (window.available_ns-window.t_ns < 2*NS))
        slots = slots[slots >= 599]
        if len(slots):
            for r in segment_rows(window, slots, shift, prior_levels, prior_days):
                if clock=="contact":
                    # Publication times can tie; key by the underlying second.
                    i = r.pop("segment_index")
                    r.update(contacts[i])
                    r["next_poi_px"] = r["target_px"]
                    r["target_px"] = r["arrival_px"]
                    r["target_distance"] = 3.+(r["arrival_px"]-r["anchor"])*r["sign"]
                    r["named_target"] = 1
                    for field in ("age","stop","repeats"):
                        r["target_"+field] = r["arrival_"+field]
                    r["target_published_ns"] = r["arrival_published_ns"]
                    last_anchor = r["decision_ns"]
                else:
                    r.pop("segment_index")
                rows.append(r)
    if not rows:
        return []
    # Bound memory by reading only row groups intersecting admitted episodes.
    qfile = pq.ParquetFile(market/"quotes.parquet")
    qt_col = qfile.schema_arrow.names.index("available_ns")
    groups = []
    for g in range(qfile.num_row_groups):
        st = qfile.metadata.row_group(g).column(qt_col).statistics
        groups.append((st.min, st.max) if st and st.has_min_max else (-np.inf, np.inf))
    for r in rows:
        d = r["decision_ns"]
        ids = [j for j,(a,b) in enumerate(groups) if b>d and a<=d+542*NS]
        ans = ("censored", np.nan, np.nan, -1, -1)
        if ids:
            q = qfile.read_row_groups(ids, columns=["available_ns","bid_nano","ask_nano","valid","epoch"]).to_pandas()
            t = q.available_ns.to_numpy()
            if np.any(np.diff(t)<0):
                raise ValueError("Unordered native quote publications")
            bid = q.bid_nano.to_numpy()/NS
            ask = q.ask_nano.to_numpy()/NS
            ok = q.valid.to_numpy() & (q.epoch.to_numpy()==r["epoch"]) & (ask>=bid) & (bid>0)
            ans = race(t, bid, ask, ok, d, r["anchor"], r["sign"], r["target_distance"])
        r.update(zip(("outcome","follow","fade","entry_ns","exit_ns"), ans))
        r.update(date=c["date"], symbol=c["symbol"], capture=c["key"], clock=clock)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="smoke test, writes separate directory")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--clock", choices=["grid","contact"], default="grid")
    args = parser.parse_args()
    cs = json.loads((ROOT/"training_catalog.json").read_text())["captures"]
    cs = sorted((c for c in cs if c["eligible"]), key=lambda c:c["date"])
    for prev, cur in zip(cs, cs[1:]):
        days = (pd.Timestamp(cur["date"])-pd.Timestamp(prev["date"])).days
        if cur["symbol"] == prev["symbol"] and 0 < days <= 4:
            cur.update(previous=prev["key"], prior_days=days)
    weekdays = (2,4) if args.clock=="contact" else (1,3)
    cs = [c for c in cs if pd.Timestamp(c["date"]).weekday() in weekdays]
    out = OUT/"contact" if args.clock=="contact" else OUT
    out = out if args.limit is None else out/"smoke"
    out.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        from itertools import repeat
        for i, day in enumerate(pool.map(build_day, cs[:args.limit], repeat(args.clock))):
            rows.extend(day)
            if i % 10 == 0:
                print(f"{i+1} captures, {len(rows)} anchors", flush=True)
    pd.DataFrame(rows).to_parquet(out/"events.parquet", index=False)
    (out/"captures.json").write_text(json.dumps([c["key"] for c in cs[:args.limit]], indent=2))
    print(f"{len(rows)} anchors written to {out}", flush=True)


if __name__ == "__main__":
    main()
