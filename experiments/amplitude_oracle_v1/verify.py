"""Independent, development-only replay from the original native quote parquet.

Checks the entire outcome ledger for risk grades, accounting and keys, then
reconstructs a deterministic stratified sample without importing the simulator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from spectrum.market.calendar import MarketCalendar

ROOT = Path(__file__).resolve().parents[2]
NS = 1_000_000_000
STATUS = ("NO_ENTRY", "COMPLETE", "UNKNOWN", "MISSED")
REASON = ("NO_TOUCH", "NO_CONFIRM", "TTL_LATENCY", "TARGET", "HARD_STOP",
          "GRACE_TIMER", "EXTRA_ADVERSE", "TIMEOUT", "DATA_GAP", "TAPE_END",
          "BAD_QUOTE", "NO_ANCHOR")


def _name(value, names):
    return names[int(value)] if isinstance(value, (int, np.integer, float, np.floating)) else str(value)


def _native(source, origin, calendar, start, end):
    # Include a quote strictly before a possible in-flight fill and evidence
    # strictly beyond the maximum possible horizon. Missing support stays absent.
    raw = pq.read_table(
        source, columns=["available_ns", "epoch", "valid", "bid_nano", "ask_nano"],
        filters=[("available_ns", ">=", origin - (start + 6) * NS),
                 ("available_ns", "<=", origin + end * NS)]
    ).to_pandas()
    stamps = raw.available_ns.to_numpy()
    first = origin - start * NS
    anchor = stamps.searchsorted(first, side="right") - 1
    if anchor < 0 or first - stamps[anchor] > 5 * NS:
        return None
    raw = raw.iloc[anchor:]
    t = raw.available_ns.to_numpy()
    if np.any(np.diff(t) < 0):
        raise AssertionError("Unordered native publication clock")
    seconds, inv = np.unique(t // NS, return_inverse=True)
    good = (raw.valid.to_numpy() & (raw.epoch.to_numpy() == raw.epoch.iloc[0]) &
            (raw.epoch.to_numpy() >= 0) & (raw.bid_nano.to_numpy() > 0) &
            (raw.ask_nano.to_numpy() > raw.bid_nano.to_numpy()) &
            ~calendar.closed(seconds * NS)[inv])
    good[1:] &= np.diff(t) <= 5 * NS
    bad = np.flatnonzero(~good)
    if bad.size:
        raw = raw.iloc[:bad[0]]
    if raw.empty:
        return None
    raw = raw.drop_duplicates(subset="available_ns", keep="last")
    return (raw.available_ns.to_numpy(), raw.bid_nano.to_numpy() / 1e9,
            raw.ask_nano.to_numpy() / 1e9, int(raw.epoch.iloc[0]))


def _prefix_checks(check, origin, tape):
    timestamp, bid, ask = tape
    clock = int(origin.decision_ns)
    scale = int(origin.scale_s)
    seconds = clock + np.arange(-scale,1,dtype=np.int64)*NS
    ix = timestamp.searchsorted(seconds, side="right")-1
    check("native_observed_shape", (ix >= 0) & (seconds-timestamp[ix] <= 5*NS))
    mid = .5*(bid[ix]+ask[ix])
    lo, hi = mid[:scale//2].min(), mid[:scale//2].max()
    check("native_formation_edges", np.isclose([lo,hi,mid[-1]], [origin.lower,origin.upper,origin.mid], rtol=0,atol=1e-9))
    events = []
    low_ready = high_ready = False
    for price in mid[scale//2:]:
        z = (price-lo)/(hi-lo)
        low_ready |= z >= .35
        high_ready |= z <= .65
        if low_ready and -.15 <= z <= .15:
            events.append(-1)
            low_ready = False
        elif high_ready and .85 <= z <= 1.15:
            events.append(1)
            high_ready = False
    halves = np.count_nonzero(np.diff(events))
    check("native_alternating_visits",
          np.array([events.count(-1),events.count(1),halves,halves//2]) ==
          np.array([origin.low_visits,origin.high_visits,origin.half_crossings,origin.iterations]))


def _admission(feature_file, clock, epoch):
    # Late feature publication can reorder rows. Equal times preserve file order.
    window = pq.read_table(feature_file, columns=["available_ns","epoch","entry_allowed"],
                           filters=[("available_ns",">=",clock-2*NS),("available_ns","<=",clock)]).to_pandas()
    if window.empty:
        return False
    latest = window.loc[window.available_ns.eq(window.available_ns.max())].iloc[-1]
    return bool(latest.entry_allowed) and latest.epoch == epoch


def _first(mask):
    indices = np.flatnonzero(mask)
    return None if indices.size == 0 else int(indices[0])


def _reference(tape, origin, p, game_end=None, include_curve=False):
    if tape is None:
        return {"status": "UNKNOWN"}
    t, bid, ask = tape
    deadline = min(origin + 120 * NS, game_end) if game_end is not None else origin + 120 * NS
    side = int(p.side)
    progress = side * ((bid + ask) * .5 - p.entry_level)
    before_ttl = t <= deadline
    arm = _first(before_ttl & (progress > 0))
    touch = None if arm is None else _first(before_ttl & (np.arange(len(t)) > arm) & (progress <= 0))
    signal = touch
    if touch is not None and p.confirm_distance > 0:
        signal = _first(before_ttl & (np.arange(len(t)) > touch) & (progress >= p.confirm_distance))
    if signal is None:
        if t[-1] < deadline:
            return {"status": "UNKNOWN"}
        return {"status": "NO_ENTRY", "reason": "NO_TOUCH" if touch is None else "NO_CONFIRM"}
    entry_t = int(t[signal]) + 100_000_000
    if entry_t > deadline:
        return {"status": "MISSED", "reason": "TTL_LATENCY"}
    if entry_t > t[-1]:
        return {"status": "UNKNOWN"}
    if entry_t == game_end:
        return {"status": "MISSED", "reason": "NO_HOLD_TIME"}
    fill_idx = int(t.searchsorted(entry_t, side="right") - 1)
    opens, closes = (ask, bid) if side == 1 else (bid, ask)
    entry_px = float(opens[fill_idx])
    timeout = entry_t + int(round(float(p.horizon_s) * NS))
    if game_end is not None:
        timeout = min(timeout,game_end)
    stop_start = None
    exit_reason, exit_t = "TIMEOUT", timeout
    last_observed = int(t[-1])
    # Enter at the exact latency clock, then observe each executable quote.
    # The loop processes support intervals with constant quote. A grace expiry
    # strictly before the next quote needs no publication at that timestamp.
    for k in range(fill_idx, len(t)):
        now = entry_t if k == fill_idx else int(t[k])
        if now >= timeout:
            break
        mark = float(closes[k])
        if side * (mark - p.target_level) >= 0:
            exit_reason, request = "TARGET", now
        elif side * (mark - p.stop_level) <= 0:
            if p.grace_s <= 0:
                exit_reason, request = "HARD_STOP", now
            elif p.extra_adverse > 0 and side * (p.stop_level - mark) + 1e-10 >= p.extra_adverse:
                exit_reason, request = "EXTRA_ADVERSE", now
            else:
                if stop_start is None:
                    stop_start = now
                expiry = stop_start + int(round(p.grace_s * NS))
                next_t = int(t[k+1]) if k + 1 < len(t) else last_observed + 1
                if expiry < next_t and expiry < timeout and expiry <= last_observed:
                    exit_reason, request = "GRACE_TIMER", max(expiry, now)
                else:
                    continue
        else:
            stop_start = None
            continue
        exit_t = request + 100_000_000
        if exit_t >= timeout:
            exit_t, exit_reason = timeout, "TIMEOUT"
        break
    partial = {"entry_offset_ns": entry_t-origin, "entry_price": entry_px}
    if exit_t > last_observed:
        return {"status":"UNKNOWN", **partial}
    last = int(t.searchsorted(exit_t, side="right") - 1)
    path = side * (closes[fill_idx:last+1] - entry_px)
    peaks = np.maximum.accumulate(np.maximum(0., path))
    return {"status": "COMPLETE", "reason": exit_reason, **partial,
            **({"curve":path-.30} if include_curve else {}),
            "exit_price": float(closes[last]), "exit_offset_ns": exit_t-origin,
            "net": float(path[-1]) - .30, "mae": max(0., float(-path.min())),
            "mfe": max(0., float(path.max())), "giveback": float(np.max(peaks-path)),
            "hold_s": (exit_t-entry_t)/NS}


def verify_run(output_directory, per_reason=2):
    folder = Path(output_directory)
    cfg = json.loads((folder/"config.json").read_text())
    receipt = json.loads((folder/"receipt.json").read_text())
    if (cfg["entry_ttl_s"],cfg["latency_ms"],cfg["max_gap_s"],cfg["fee"]) != (120,100,5,.30):
        raise ValueError("Unrecognised execution contract for independent replay")
    origins = pd.read_parquet(folder/"origins.parquet").set_index("origin_id", verify_integrity=True)
    plans = pd.read_parquet(folder/"plans.parquet").set_index("plan_id", verify_integrity=True)
    if origins.empty or origins.date.astype(str).max() >= "2026-05-01":
        raise ValueError("Expected a nonempty development-only run")
    set_dates = set(origins.date.astype(str))
    manifest = json.loads((ROOT/"data/derived/full_mbo_v1/manifest.json").read_text())
    captures = {}
    catalog_hashes = {}
    for capture in manifest["captures"]:
        selection = capture["entry"]["selection"]
        date = selection["date"]
        if date in set_dates and capture["status"] == "COMPLETE" and not selection.get("context_only"):
            captures.setdefault(date, []).append((Path(capture["market"]),Path(capture["features"]),int(selection["selection_available_ns"])))
            catalog_hashes[date] = (capture["market_payloads"]["quotes.parquet"],capture["feature_sha256"])
    calendar = MarketCalendar()
    rng = np.random.default_rng(41182)
    samples = {}
    failures = Counter()
    checks = Counter()
    status_counts = Counter()
    opened = []
    raw_mismatch = []
    def check(name, mask):
        mask = np.asarray(mask, dtype=bool)
        checks[name] += int(mask.size)
        if not mask.all():
            failures[name] += int(np.count_nonzero(~mask))
    for filename in ("plans.parquet","origins.parquet","outcomes.parquet"):
        with (folder/filename).open("rb") as stream:
            check("artifact_hash", [hashlib.file_digest(stream,"sha256").hexdigest()==receipt["sha256"][filename]])
    plan_positions = {key:i for i,key in enumerate(plans.index)}
    seen = np.zeros((len(origins), len(plans)), dtype=np.uint16)
    for batch in pq.ParquetFile(folder/"outcomes.parquet").iter_batches(batch_size=65536):
        frame = batch.to_pandas()
        oi = origins.index.get_indexer(frame.origin_id)
        pi = frame.plan_id.map(plan_positions)
        if np.any(oi < 0) or pi.isna().any():
            raise ValueError("Outcome with unknown origin or plan")
        np.add.at(seen, (oi,pi.to_numpy(dtype=int)),1)
        check("eligible_parent", origins.eligible.to_numpy()[oi])
        status = frame.status.map(dict(enumerate(STATUS)))
        status_counts.update(status.value_counts().to_dict())
        done = status == "COMPLETE"
        q = frame.loc[done]
        opened.append(frame.loc[frame.entry_offset_ns.ge(0), ["origin_id","entry_offset_ns"]].drop_duplicates())
        check("known_status_code", status.notna())
        check("unknown_money_missing", frame.loc[~done,"net"].isna())
        check("hold_cap", (q.hold_s >= 0) & (q.hold_s <= q.horizon_s) & (q.horizon_s <= 540))
        check("duration", np.isclose((q.exit_offset_ns-q.entry_offset_ns)/NS, q.hold_s, rtol=0, atol=2e-5))
        check("net_cash", np.isclose(q.side*(q.exit_price-q.entry_price)-.30, q.net, rtol=0, atol=1e-7))
        check("risk_measures", (q.mae>=0) & (q.mfe>=0) & (q.giveback>=0))
        # Fixed eight-decimal monetary rounding at the comparison boundary.
        risk = q.risk_unit.round(8)
        mae, net, giveback = q.mae.round(8), q.net.round(8), q.giveback.round(8)
        check("risk_unit", np.isclose(frame.risk_unit,np.maximum(.50,.25*origins.width.to_numpy()[oi]),atol=1e-7,rtol=0))
        for name, expected in [
            ("strict_ok", (net >= (.50*risk).round(8))&(mae<=(.75*risk).round(8))&(giveback<=risk)),
            ("favorable_ok", (net>0)&(mae<=(1.5*risk).round(8))&(giveback<=(2*risk).round(8)))
        ]:
            check(name, q[name].eq(expected).fillna(False))
            check(name+"_unknown", frame.loc[status=="UNKNOWN",name].isna())
            check(name+"_no_entry", frame.loc[status.isin(["NO_ENTRY","MISSED"]),name].eq(False).fillna(False))
        frame["_sample_rank"] = rng.random(len(frame))
        for key, group in frame.groupby(["status","reason","side"], sort=False):
            choices = group.nsmallest(per_reason,"_sample_rank")
            if key in samples:
                choices = pd.concat([choices,samples[key]],ignore_index=True).nsmallest(per_reason,"_sample_rank")
            samples[key] = choices
    check("each_eligible_plan_once", seen == origins.eligible.to_numpy(bool)[:,None])
    if not samples:
        raise ValueError("Run contains no outcomes")
    selected = pd.concat(list(samples.values())).sort_values("origin_id")
    entries = pd.concat(opened,ignore_index=True).drop_duplicates().join(origins[["decision_ns","date"]],on="origin_id")
    audit = Counter()
    day_receipts = {day["date"]:day for day in receipt["days"]}
    for date in sorted(set_dates):
        [(market,features,selected_at)] = captures[date]
        native = ROOT/market/"quotes.parquet"
        feature = ROOT/features/"features.parquet"
        for path, wanted in zip((native,feature),catalog_hashes[date],strict=True):
            with path.open("rb") as stream:
                check("catalog_data_hash", [hashlib.file_digest(stream,"sha256").hexdigest() == wanted])
        check("run_claimed_native_hash", [day_receipts[date]["source_sha256"] == catalog_hashes[date][0]])
        day_entries = entries[entries.date.eq(date)]
        n = pq.read_table(native,columns=["available_ns","epoch"]).to_pandas()
        a = pd.read_parquet(feature,columns=["available_ns","epoch","entry_allowed"]).sort_values("available_ns",kind="stable")
        def permitted(clock):
            times = np.asarray(clock,dtype=np.int64)
            ai = a.available_ns.to_numpy().searchsorted(times,side="right")-1
            ni = n.available_ns.to_numpy().searchsorted(times,side="right")-1
            return ((ai>=0)&(ni>=0)&(times>=selected_at)&
                    (times-a.available_ns.to_numpy()[ai]<=2*NS)&a.entry_allowed.to_numpy()[ai]&
                    (a.epoch.to_numpy()[ai]==n.epoch.to_numpy()[ni]))
        eligible = origins.loc[origins.date.eq(date)&origins.eligible,"decision_ns"]
        check("all_origin_admissions", permitted(eligible))
        fill = day_entries.decision_ns + day_entries.entry_offset_ns
        audit["distinct_origin_fill_times"] += len(fill)
        audit["gate_false_at_trigger"] += int((~permitted(fill-100_000_000)).sum())
        audit["gate_false_at_fill"] += int((~permitted(fill)).sum())
    raw_examples = []
    for key, group in selected.groupby("origin_id",sort=False):
        origin = origins.loc[key]
        date = str(origin.date)
        [(market, features, selected_at)] = captures[date]
        check("selection_available", [origin.decision_ns >= selected_at])
        clock = int(origin.decision_ns)
        history = _native(ROOT/market/"quotes.parquet",clock,calendar,int(origin.scale_s),666)
        if history is None:
            raise ValueError(f"Eligible origin has unavailable native history: {key}")
        check("native_feature_admission", [_admission(ROOT/features/"features.parquet", clock, history[3])])
        history = history[:3]
        _prefix_checks(check, origin, history)
        anchor = int(history[0].searchsorted(clock, side="right")-1)
        quotes = tuple(arr[anchor:] for arr in history)
        for p in group.itertuples():
            expected = _reference(quotes,int(origin.decision_ns),p)
            actual_status = _name(p.status,STATUS)
            raw_examples.append({"date": date, "origin_id": int(key) if isinstance(key,(int,np.integer)) else str(key),
                                 "plan_id":str(p.plan_id), "status":actual_status,"reason":_name(p.reason,REASON)})
            for col, value in expected.items():
                actual = getattr(p,col)
                if col in ("reason","status"):
                    actual = _name(actual,REASON if col=="reason" else STATUS)
                    ok = actual == value
                elif col.endswith("_ns"):
                    ok = actual == value
                else:
                    ok = np.isclose(actual,value,atol=2e-7,rtol=0)
                check("native_"+col,[ok])
                if not ok and len(raw_mismatch)<20:
                    raw_mismatch.append({**raw_examples[-1],"field":col,"saved":str(actual),"expected":str(value)})
    return {"status":"PASS" if not failures else "FAIL", "checks":dict(checks), "failures":dict(failures),
            "outcome_counts":dict(status_counts), "raw_cases":raw_examples,
            "origin_order_admission_diagnostic":dict(audit),
            "native_mismatches":raw_mismatch}


def verify_repeat(repeat_directory):
    folder = Path(repeat_directory)
    plans = pd.read_parquet(folder/"plans.parquet").set_index("plan_id")
    games = pd.read_parquet(folder/"games.parquet")
    ledger = pd.read_parquet(folder/"attempts.parquet")
    cols = ["date","decision_ns","plan_id"]
    if str(games.date.max()) >= "2026-05-01" or ledger.empty:
        raise ValueError("Expected nonempty development repeat run")
    main = json.loads((folder.parent/"receipt.json").read_text())
    sources = {r["date"]:Path(r["source"]) for r in main["days"]}
    manifest = json.loads((ROOT/"data/derived/full_mbo_v1/manifest.json").read_text())
    features = {str(ROOT/r["market"]/"quotes.parquet"):ROOT/r["features"]/"features.parquet"
                for r in manifest["captures"] if r["status"]=="COMPLETE" and "features" in r}
    if ledger.duplicated(cols+["attempt"]).any() or games.duplicated(cols+["policy"]).any():
        raise AssertionError("Duplicate strategy or attempt")
    ledger = ledger.sort_values(cols+["attempt"]).reset_index(drop=True)
    grouped = ledger.groupby(cols,sort=False)
    previous = grouped.exit_ns.shift(fill_value=-1).to_numpy(np.int64)
    expected_arm = np.where(ledger.attempt.eq(1),ledger.decision_ns,previous+NS)
    counts = Counter()
    failures = Counter()
    details = []
    def check(key, ok):
        ok = np.atleast_1d(np.asarray(ok,dtype=bool))
        counts[key] += int(ok.size)
        if not ok.all():
            failures[key] += int(np.count_nonzero(~ok))
    check("rearm",ledger.arm_ns == expected_arm)
    check("ttl",ledger.expiry_ns == np.minimum(ledger.arm_ns+120*NS,ledger.decision_ns+540*NS))
    filled = ledger[ledger.status.eq("COMPLETE")]
    check("entry_in_window",(filled.arm_ns < filled.entry_ns)&(filled.entry_ns<=filled.expiry_ns))
    check("game_end",filled.exit_ns <= filled.decision_ns+540*NS)
    check("trade_order",filled.exit_ns >= filled.entry_ns)
    check("same_game_after_fill",(ledger.attempt==1)|(previous>=0))
    # Stratify the sample by exit reason and subsequent attempts. Additionally
    # include the games with the largest trade count on both development splits.
    codes = ledger.groupby(["reason",ledger.attempt.gt(1),"split"],sort=True).sample(n=1,random_state=404)
    largest = games[games.policy.eq("REPEAT")].sort_values("completed_trades").groupby("split").tail(3)
    picked = pd.concat([codes[cols],largest[cols]]).drop_duplicates()
    lookup = games.set_index(cols+["policy"],verify_integrity=True)
    calendar = MarketCalendar()
    for r in picked.itertuples(index=False):
        key = r.date,r.decision_ns,r.plan_id
        ref = lookup.loc[(*key,"REPEAT")]
        clock = int(r.decision_ns)
        end = clock+540*NS
        source = sources[r.date]
        history = _native(source,clock,calendar,360,555)
        if history is None:
            raise ValueError(f"Selected game has no starting support {key}")
        t,bid,ask,epoch = history
        meta = plans.loc[r.plan_id]
        edge = float(ref.lower if meta.side==1 else ref.upper)
        width = float(ref.upper-ref.lower)
        def tick(x):
            return round(np.rint(x/.10)*.10,8)
        side = meta.side
        stop = tick(edge-side*width*meta.stop_fraction)
        stop = min(stop,tick(edge)-.10) if side==1 else max(stop,tick(edge)+.10)
        p = SimpleNamespace(side=side, entry_level=tick(edge+side*width*meta.zone_fraction),
                            confirm_distance=max(.10,tick(.12*width)) if meta.entry_mode=="return" else 0.,
                            target_level=tick(edge+side*width*meta.target_fraction),
                            stop_level=round(stop,8), horizon_s=meta.horizon_s,grace_s=meta.grace_s,
                            extra_adverse=meta.extra_adverse)
        records = grouped.get_group(key)
        curves, results = [], []
        arm = clock
        for saved in records.itertuples(index=False):
            check("native_rearm",arm==saved.arm_ns)
            ix = int(t.searchsorted(arm,side="right")-1)
            if arm > t[-1] or ix<0:
                result = {"status":"UNKNOWN"}
            else:
                a = pq.read_table(features[str(source)], columns=["available_ns","epoch","entry_allowed"],
                                  filters=[("available_ns",">=",arm-2*NS),("available_ns","<=",arm)]).to_pandas()
                if a.empty:
                    result = {"status":"UNKNOWN"}
                else:
                    latest = a[a.available_ns.eq(a.available_ns.max())].iloc[-1]
                    if latest.epoch != epoch:
                        result = {"status":"UNKNOWN"}
                    elif not latest.entry_allowed:
                        result = {"status":"NO_ENTRY","reason":"REARM_DISABLED"}
                    else:
                        result = _reference((t[ix:],bid[ix:],ask[ix:]),arm,p,end,include_curve=True)
            check("native_attempt_status",result["status"]==saved.status)
            if "reason" in result:
                check("native_attempt_reason",result["reason"]==saved.reason)
            if "entry_offset_ns" in result:
                check("native_entry_time",arm+result["entry_offset_ns"]==saved.entry_ns)
                check("native_entry_price",np.isclose(result["entry_price"],saved.entry_price,atol=1e-7,rtol=0))
            if result["status"]=="COMPLETE":
                exit_t = arm+result["exit_offset_ns"]
                check("native_exit_time",exit_t==saved.exit_ns)
                check("native_trade_money",np.isclose(result["net"],saved.net,atol=1e-7,rtol=0))
                curves.append(result.pop("curve"))
                arm = exit_t+NS
            results.append(result)
        check("native_attempts_exhausted",results[-1]["status"]!="COMPLETE" or arm>=end)
        for policy in ("REPEAT","FIRST_ONLY","STOP_AFTER_FIRST_LOSS"):
            saved_game = lookup.loc[(*key,policy)]
            marks = [np.array([0.])]
            total = 0.
            known = True
            for idx, result in enumerate(results):
                if result["status"]!="COMPLETE":
                    known = result["status"]!="UNKNOWN"
                    break
                marks.append(total+curves[idx])
                total += result["net"]
                if policy=="FIRST_ONLY" or (policy=="STOP_AFTER_FIRST_LOSS" and round(result["net"],8)<0):
                    break
            check("native_game_support",known==(saved_game.status=="KNOWN"))
            if known:
                track = np.concatenate(marks)
                actual = [track[-1], -track.min(), np.max(np.maximum.accumulate(track)-track)]
                check("native_game_risk",np.isclose(actual,[saved_game.game_net,saved_game.game_mae,saved_game.game_drawdown],atol=1e-7,rtol=0))
        details.append({"date":str(r.date),"decision_ns":clock,"plan_id":int(r.plan_id),"attempts":len(records)})
    return {"status":"PASS" if not failures else "FAIL","checks":dict(counts),"failures":dict(failures),"raw_games":details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    result = verify_repeat(args.run) if args.repeat else verify_run(args.run)
    payload = json.dumps(result,ensure_ascii=False,indent=2)
    if args.write:
        (args.run/"native_verification.json").write_text(payload,encoding="utf8")
    print(payload)
    raise SystemExit(result["status"] != "PASS")
