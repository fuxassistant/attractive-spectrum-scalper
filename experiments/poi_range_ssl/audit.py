"""Independent level/landmark checks and sample reconstruction of a one-lot queue."""
import json
from itertools import groupby

import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.passive_native_audit import fifo, raw_tape
from experiments.poi_route_risk.prepare import CACHE, NS, ROOT, quotes
from .data import DISTANCES, HORIZONS, OFFSETS, OUT, Day


def first_stay(path, lower, upper, dwell):
    signs = np.where(path >= upper, 2, np.where(path <= lower, 0, 1))
    elapsed = 0
    for side, group in groupby(signs):
        length = sum(1 for _ in group)
        if side != 1 and length >= dwell:
            return int(side), elapsed + dwell - 1
        elapsed += length
    return 1, -1


def audit_labels():
    meta = pd.read_parquet(OUT / "origins.parquet")
    saved = np.load(OUT / "visits.npz")
    xs, levels, events = saved["X"], saved["levels"], saved["events"]
    sample = np.random.default_rng(4027).choice(len(meta), size=160, replace=False)
    checked = 0
    close_to_boundary = 0
    for date, rows in meta.loc[sample].groupby("date"):
        frame = pd.read_parquet(CACHE / date / "seconds.parquet")
        for ix, r in rows.iterrows():
            i = frame.t.searchsorted(r.visit_ns)
            past = Day(frame.iloc[:i+1])
            london = pd.Timestamp(date+" 08:00", tz="Europe/London").value
            x, low, high = past.window(i, (r.visit_ns-london)/(3600*NS))
            np.testing.assert_array_equal(xs[ix], x)
            np.testing.assert_equal((r.low, r.high), (low, high))
            # Exclude the 17:00 closing observation. Stop at the first break.
            ahead = frame.iloc[i+1 : min(len(frame)-1, i+5401)]
            split = np.flatnonzero(ahead.seg.ne(r.seg))
            if len(split):
                ahead = ahead.iloc[:split[0]]
            path = (ahead.ask.to_numpy() + ahead.bid.to_numpy()) / 2
            # Independent integer nanodollar arithmetic; all frozen thresholds are exact on this grid.
            prices = np.rint(path*NS).astype(np.int64)
            origin, scale, low, high = (round(v*NS) for v in (r.mid,r.scale,low,high))
            p = prices-origin
            for j, h in enumerate(HORIZONS):
                if len(p) < 60*h:
                    assert (levels[ix, j] == -1).all()
                    continue
                chunk = p[:60*h]
                offsets = np.rint(OFFSETS*scale).astype(np.int64)
                distances = np.rint(DISTANCES*scale).astype(np.int64)
                ideal = (sum(chunk[-1] >= offsets), sum(chunk.max() >= distances), sum(-chunk.min() >= distances))
                close_to_boundary += sum(np.array(ideal) != levels[ix,j])
                np.testing.assert_array_equal(levels[ix, j], ideal)
                checked += 1
            loc, k = first_stay(prices[:300], low-scale//4, high+scale//4, 15)
            rad = max(5*NS, 2*scale)
            large, _ = first_stay(prices, origin-rad, origin+rad, 60)
            if k < 0 and len(path) < 300:
                loc = -1
            if large == 1 and len(path) < 5400:
                large = -1
            width = np.ptp(prices[240:300]) if len(path) >= 300 else np.nan
            shrink = (0 if 4*width <= 3*(high-low) else (2 if 2*width >= 3*(high-low) else 1)) if np.isfinite(width) and r.width > 0 else -1
            pre = prices[:min(300,len(path)) if k < 0 else k]
            rot = int(np.any(pre <= low) and np.any(pre >= high)) if len(pre) and r.width > 0 else -1
            if rot == 0 and k < 0 and len(path) < 300:
                rot = -1
            np.testing.assert_array_equal(events[ix], (loc, large, shrink, rot))
    probs = np.load(OUT / "probabilities.npz")
    for name in probs.files:
        arr = probs[name]
        np.testing.assert_allclose(arr.sum(-1), 1, atol=2.e-6)
        assert arr.min() >= -1.e-6
        if name.endswith(("_L1", "_L2")):
            hit=1-np.cumsum(arr,axis=-1)[..., :-1]
            assert np.diff(hit,axis=1).min() >= -2.e-6
            endpoint=probs[name[:-1]+"0"].cumsum(axis=-1)[..., :-1]
            n=len(DISTANCES)
            end_on_side=1-endpoint[...,n:] if name.endswith("1") else endpoint[...,:n][...,::-1]
            assert (hit-end_on_side).min() >= -2.e-6
    return {"prefixes":len(sample), "price_horizons":checked, "exact_boundary_disagreements":int(close_to_boundary),
            "probability_arrays":len(probs.files)}


def native_sample():
    sources = {s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    members = {m["key"]:m for m in json.loads((ROOT/"run_config.json").read_text())["members"]}
    frame = pd.read_parquet(OUT/"fills.parquet")
    frame = frame[frame.eligible & frame.latency_ms.eq(100)]
    records = []
    for date in ("2026-08-03", "2026-08-24"):
        src = sources[date]
        capture = ROOT/"market"/src["key"]
        cap = json.loads((capture/"manifest.json").read_text())["input"]
        q = pd.read_parquet(capture/"quotes.parquet", columns=["source_ordinal","available_ns"])
        def check(field, ok):
            if not ok:
                raise AssertionError(f"{date} {field}")
        raw = raw_tape(members[src["key"].split("/")[0]], cap, q, check)
        ords, timestamps = q.source_ordinal.to_numpy(), q.available_ns.to_numpy()
        t, bid, ask, _, _ = quotes(src)
        for side, key in ((1,"buy"),(-1,"sell")):
            g = frame[frame.date.eq(date)].sort_values("visit_ns")
            g = g[g[key+"_proof"].isin(["behind","through","worse","refill","expired"])]
            for row in g.drop_duplicates(key+"_proof").itertuples():
                arr = int(row.visit_ns) + 100_000_000
                limit = int(round((row.low if side == 1 else row.high) * NS))
                kind, stamp, ahead = fifo(raw, ords, timestamps, arr, arr+60*NS, side, limit)
                assert kind == getattr(row,key+"_proof"), (date,side,kind)
                assert ahead == getattr(row,"ahead_"+key), (date,side,kind,ahead)
                if kind != "expired":
                    assert stamp == getattr(row,key+"_stamp")
                if row.status == "single" and np.isfinite(row.exit_px):
                    k = t.searchsorted(row.exit_ns)
                    prices = bid if row.side == 1 else ask
                    assert t[k] == row.exit_ns and prices[k] == round(row.exit_px*NS)
                records.append(dict(date=date,side=side,proof=kind,episode=row.episode_id,ahead=int(ahead)))
    assert records
    return records


if __name__ == "__main__":
    report = dict(prices=audit_labels(), native=native_sample())
    (OUT/"audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["prices"], len(report["native"]))
