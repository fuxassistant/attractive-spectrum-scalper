"""Transfer frozen five-field scores to the independently organized September GCZ6 recordings."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.poi_atlas.later import OUT as CALENDAR, inventory
from experiments.poi_persistence.replay import Book, confirmed_signal, retry
from experiments.poi_persistence.transfer import Day, LATENCY, NS, campaigns, rebuild
from experiments.poi_selfcrit_90.scores import day_interval
from .models import OUT, choose, realized


def stop_paths(day, market, row):
    anchor = int(row["ts"])
    stamp, stop = int(row["decision_ns"]), int(row["first_end_ns"])
    side, risk, width = int(row["side"]), float(row["risk"]), float(row["width"])
    start = market.t.searchsorted(stamp + LATENCY)
    paid = (market.ask if side == 1 else market.bid)[start] / NS
    stop_i = market.t.searchsorted(stop)
    assert market.t[stop_i] == stop
    stopped = (market.bid if side == 1 else market.ask)[stop_i] / NS
    initial_cash = side * (stopped - paid)
    np.testing.assert_allclose(initial_cash, row["oneshot"], rtol=0, atol=1e-8)
    epoch, deadline = market.seg[start], anchor + 300 * NS
    assert epoch >= 0 and market.seg[stop_i] == epoch
    historical, _ = market.samples(anchor + np.arange(-59, 1) * NS)
    geometry = historical.min() if side == 1 else historical.max()
    wall_pairs = [("zone", geometry), ("paid", paid)]
    for protocol, wall in wall_pairs:
        record = dict(date=day, anchor_ns=anchor, variant=protocol, side=side, stop_ns=stop,
                      initial_cash=initial_cash, original_paid=paid, zone_wall=geometry, wall=wall, risk=risk)
        end = min(stop + 60 * NS, deadline - 2 * LATENCY)
        seconds = np.arange((stop // NS + 1) * NS, end + 1, NS, dtype=np.int64)
        mid, seg = market.samples(seconds)
        signal, when = confirmed_signal(seconds, mid, seg == epoch, stop, max(stop, end), wall, side,
                                       max(.10, .15 * width))
        record.update(signal=signal, decision_ns=when)
        if signal not in ("acceptance", "reclaim"):
            yield record
            continue
        current = market.t.searchsorted(when, "right") - 1
        assert market.seg[current] == epoch and market.t[current] <= when
        mid_cut = (market.bid[current] + market.ask[current]) / (2 * NS)
        record.update(reclaimed=int(signal == "reclaim"), seconds_to_signal=(when - stop) / NS,
                      wall_gap_r=side * (mid_cut - wall) / risk,
                      spread_now_r=(market.ask[current] - market.bid[current]) / (NS * risk),
                      quote_ns=int(market.t[current]))
        # Restrict continuations to this unique contiguous support segment.
        hi = market.t.searchsorted(deadline + NS, "right")
        breaks = np.flatnonzero(market.seg[current:hi] != epoch)
        if breaks.size:
            hi = current + int(breaks[0])
        window = slice(current, hi)
        book = Book(market.t[window], market.bid[window] / NS, market.ask[window] / NS,
                    market.bq[window], market.aq[window])
        base = dict(risk=risk, initial_pnl=initial_cash, side=side, min_mark=min(0., initial_cash),
                    incremental_pnl=0., qty=0, entry_ns=-1, action_exit_ns=-1, entry_px=np.nan, exit_px=np.nan,
                    visible_entry_qty=0, visible_exit_qty=0)
        for direction, label in ((side, "same"), (-side, "flip")):
            action = retry(base.copy(), book, direction, 1, when, deadline, LATENCY)
            for key in ("qty", "reason", "entry_ns", "entry_px", "action_exit_ns", "exit_px", "incremental_pnl",
                        "visible_entry_qty", "visible_exit_qty"):
                record[label + "_" + key] = action[key]
            if action["qty"] and np.isfinite(action["incremental_pnl"]):
                ie, ix = market.t.searchsorted([action["entry_ns"], action["action_exit_ns"]])
                ep = (market.ask if direction == 1 else market.bid)[ie] / NS
                xp = (market.bid if direction == 1 else market.ask)[ix] / NS
                assert market.t[ie] >= when + LATENCY and market.t[ix] >= market.t[ie]
                assert min(action["visible_entry_qty"], action["visible_exit_qty"]) >= 1
                np.testing.assert_allclose([ep, xp, direction * (xp - ep)],
                    [action["entry_px"], action["exit_px"], action["incremental_pnl"]], rtol=0, atol=1e-10)
        yield record


def process(job):
    day, file = job
    q, checks = rebuild(file, day)
    data = Day(q)
    del q
    generated = campaigns(data, day)
    stored = pd.read_parquet(CALENDAR / "later_days" / (day + ".parquet"))
    current = pd.DataFrame(generated)
    pd.testing.assert_frame_equal(current[stored.columns], stored, check_dtype=False, check_exact=True)
    stop_rows = [row for row in generated if row["initial"] == "stop"]
    rows = [r for stop in stop_rows for r in stop_paths(day, data, stop)]
    print(day, len(stop_rows), "stops", flush=True)
    checks.update(anchors=len(generated), stops=len(stop_rows), historical_bank_exact=True)
    return rows, checks


def main(workers):
    jobs = inventory()
    with ProcessPoolExecutor(workers) as pool:
        items = list(pool.map(process, jobs))
    frame = pd.DataFrame([r for rows, _ in items for r in rows])
    frames = []
    bundle = joblib.load(OUT / "models.joblib")
    fields = bundle["families"]["snapshot"]
    cutoff = bundle["cutoffs"]["snapshot"]["calibrated"]
    for variant, all_stops in frame.groupby("variant"):
        observed = all_stops.signal.isin(["acceptance", "reclaim"])
        signals = all_stops.loc[observed].copy()
        signals["score_same_r"] = bundle["fits"][("snapshot", "same_r")].predict(signals[fields])
        signals["score_flip_r"] = bundle["fits"][("snapshot", "flip_r")].predict(signals[fields])
        signals["choice"] = choose(signals.score_same_r, signals.score_flip_r, cutoff)
        signals["delta"] = realized(signals.choice, signals.same_incremental_pnl, signals.flip_incremental_pnl)
        idle = all_stops.loc[~observed].copy()
        idle["choice"] = np.where(idle.signal.eq("no_signal"), 0, np.nan)
        idle["delta"] = np.where(idle.signal.eq("no_signal"), 0., np.nan)
        frames.extend([signals, idle])
    scored = pd.concat(frames, ignore_index=True)
    # Nullable nanoseconds keep native publication times exact even for unknown legs.
    native_times = pd.DataFrame([{
        k: (r.get(k) if r.get(k, -1) >= 0 else None) for k in
        ["anchor_ns", "stop_ns", "decision_ns", "quote_ns", "same_entry_ns", "same_action_exit_ns",
         "flip_entry_ns", "flip_action_exit_ns"]} | {"variant": r["variant"]}
        for rows, _ in items for r in rows], dtype=object)
    native_times = native_times.set_index(["variant", "anchor_ns"])
    scored = scored.set_index(["variant", "anchor_ns"])
    for name in native_times:
        scored[name] = pd.array(native_times[name].reindex(scored.index), dtype="Int64")
    scored = scored.reset_index()
    scored.to_parquet(OUT / "transfer_snapshot_stops.parquet", index=False)
    originals = pd.read_parquet(CALENDAR / "later_campaigns.parquet")
    totals = []
    for variant, events in scored.groupby("variant"):
        for period, part in [("all", originals), *originals.groupby("day")]:
            e = events.loc[events.date.isin(part.day.unique())]
            joined = part.merge(e[["anchor_ns", "delta"]], left_on="ts", right_on="anchor_ns", how="left",
                                validate="1:1")
            assert joined.anchor_ns.notna().equals(joined.initial.eq("stop"))
            joined.loc[joined.initial.ne("stop"), "delta"] = 0.
            known = joined.oneshot.notna() & joined.delta.notna()
            decision = e.choice.isin([1, -1])
            common = e[e.same_incremental_pnl.notna() & e.flip_incremental_pnl.notna()]
            lo, hi = day_interval(joined.loc[known, "delta"], joined.loc[known, "day"])
            totals.append(dict(variant=variant, period=period, dates=part.day.nunique(), anchors=len(part),
                stops=len(e), public=e.signal.isin(["reclaim","acceptance"]).sum(),
                unknown_confirmation=e.signal.eq("unknown").sum(), common_anchors=known.sum(),
                proposed=decision.sum(), unknown_selected=e.loc[decision, "delta"].isna().sum(),
                common_actions=len(common), repeats=e.choice.eq(1).sum(), flips=e.choice.eq(-1).sum(),
                oneshot=joined.loc[known, "oneshot"].sum(), delta=joined.loc[known, "delta"].sum(),
                total=(joined.loc[known, "oneshot"] + joined.loc[known, "delta"]).sum(),
                lo=lo, hi=hi))
    pd.DataFrame(totals).to_csv(OUT / "transfer_snapshot_summary.csv", index=False)
    receipts = dict(model_sha256=hashlib.sha256((OUT/"models.joblib").read_bytes()).hexdigest(),
                    frozen_threshold=float(cutoff), support_gap_s=2, transfer_dates_used_for_training=0,
                    matching_historical_anchors=len(originals), dates=[info for _, info in items])
    (OUT/"transfer_snapshot_receipt.json").write_text(json.dumps(receipts, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    with threadpool_limits(2):
        main(cli.parse_args().workers)
