"""Independent artifact checks for the opening-potential research prototype.

The target oracle below does not import targets.py or its scanner. It uses
Python integers/Fractions and explicit publication order. Deterministic source
samples audit both the full shadow path and independent executable action.
Model checks reconstruct predictions directly from saved parameters rather
than calling model prediction functions. This is verification of the stated
research protocol, not fresh evidence of profitable trading.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from datetime import date, timedelta
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

NS = 1_000_000_000
H = 300 * NS
GAP = 30 * NS
LATENCY = NS // 10
PENDING = 2 * NS
ACTION_IDS = ("continuation_1r", "continuation_2r", "counter_1r", "counter_2r")
ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_hash(path, expected):
    actual = digest(path)
    if actual != expected:
        raise AssertionError(f"SHA256 mismatch: {path}")
    return actual


def _assert_equal(actual, expected, name, tolerance=2e-11):
    if isinstance(expected, (float, np.floating)):
        if np.isnan(expected):
            if not pd.isna(actual):
                raise AssertionError(f"{name}: expected NaN, got {actual}")
        elif not np.isfinite(actual) or abs(actual - expected) > tolerance:
            raise AssertionError(f"{name}: {actual} != {expected}")
    elif actual != expected:
        raise AssertionError(f"{name}: {actual} != {expected}")


def reference_origin(q, origin, coverage_end_ns):
    """Independent exact scalar target oracle on a small native source slice.

    The slice must contain the last origin publication and every subsequent
    publication through t+302s. Source coverage retains its original bound.
    """
    t = [int(x) for x in q.available_ns]
    bid = [int(x) for x in q.bid_nano]
    ask = [int(x) for x in q.ask_nano]
    epoch = [int(x) for x in q.epoch]
    good = [bool(v) and b > 0 and a > b and ep >= 0
            for v, b, a, ep in zip(q.valid, bid, ask, epoch)]
    now = int(origin["t_ns"])
    end = now + H
    coverage = int(coverage_end_ns)
    risk_decimal = max(Decimal("1"), Decimal(str(origin["amplitude"])) / 2)
    risk = int((risk_decimal / Decimal(".1")).to_integral_value(rounding=ROUND_CEILING)) * (NS // 10)
    at = bisect_right(t, now) - 1
    eligible = at >= 0 and now < coverage and good[at] and now - t[at] <= GAP
    rows = []

    def supported(j, token):
        return good[j] and epoch[j] == token and (j == 0 or t[j] - t[j - 1] <= GAP)

    def economic(side, take):
        r = dict(economic_status="INELIGIBLE", economic_reason="ORIGIN",
                 economic_reward_R=np.nan, economic_reward_usd_oz=np.nan,
                 economic_entry_ns=-1, economic_trigger_ns=-1, economic_exit_ns=-1,
                 economic_available_ns=-1, economic_release_ns=-1)
        if not eligible:
            return r
        token = epoch[at]
        r["economic_status"] = "CENSORED"
        entry = next((j for j in range(at + 1, len(t)) if t[j] > now + LATENCY), None)
        checked = [j for j in range(at + 1, len(t))
                   if t[j] <= now + PENDING and (entry is None or j <= entry)]
        if any(not supported(j, token) for j in checked):
            r["economic_reason"] = "SUPPORT"
            return r
        if entry is None or t[entry] > now + PENDING:
            last = bisect_right(t, now + PENDING) - 1
            empty = coverage > now + PENDING and now + PENDING - t[last] <= GAP
            r.update(economic_status="EMPTY" if empty else "CENSORED",
                     economic_reason="ENTRY_TIMEOUT" if empty else "COVERAGE",
                     economic_available_ns=now + PENDING)
            if empty:
                r.update(economic_reward_R=0., economic_reward_usd_oz=0., economic_release_ns=end)
            return r
        r["economic_entry_ns"] = t[entry]

        def liquidation(j):
            return bid[j] - ask[entry] if side == 1 else bid[entry] - ask[j]

        request = None
        last = entry - 1
        for j in range(entry, len(t)):
            if t[j] >= end:
                request = end
                r["economic_reason"] = "TIMEOUT"
                break
            if not supported(j, token):
                r["economic_reason"] = "SUPPORT"
                return r
            last = j
            value = liquidation(j)
            if value <= -risk or value >= take * risk:
                request = t[j]
                r["economic_reason"] = "STOP" if value <= -risk else "TAKE"
                r["economic_trigger_ns"] = request
                break
        if request is None and coverage > end and last >= entry and end - t[last] <= GAP:
            request = end
            r["economic_reason"] = "TIMEOUT"
        if request is None:
            r["economic_reason"] = "COVERAGE"
            return r
        fill = next((j for j in range(last + 1, len(t)) if t[j] > request + LATENCY), None)
        checked = [j for j in range(last + 1, len(t))
                   if t[j] <= request + PENDING and (fill is None or j <= fill)]
        if any(not supported(j, token) for j in checked):
            r["economic_reason"] = "SUPPORT"
            return r
        if fill is None or t[fill] > request + PENDING:
            r["economic_reason"] = "EXIT_TIMEOUT" if coverage > request + PENDING else "COVERAGE"
            return r
        net = Fraction(liquidation(fill), NS) - Fraction(3, 10)
        r.update(economic_status="COMPLETE", economic_reward_R=float(net / Fraction(risk, NS)),
                 economic_reward_usd_oz=float(net), economic_exit_ns=t[fill],
                 economic_available_ns=t[fill], economic_release_ns=max(end, t[fill]))
        return r

    for direction, side in enumerate((int(origin["side"]), -int(origin["side"]))):
        known = False
        path = []
        action_hits = [None, None]
        metric = dict(terminal_R=np.nan, mfe_R=np.nan, mae_R=np.nan,
                      time_underwater_fraction=np.nan, gain1_reached=np.nan,
                      return_through_zero_after_gain1=np.nan, retention_after_gain1=np.nan)
        bands = ("gain_05", "gain_1", "gain_2", "loss_05", "loss_1", "loss_2")
        metric.update({"first_" + b + "_seconds": np.nan for b in bands})
        if eligible:
            token = epoch[at]
            path = [(now, 0)]
            last = at
            observed = True
            for j in range(at + 1, len(t)):
                if t[j] > end:
                    break
                if not supported(j, token):
                    observed = False
                    break
                value = side * (bid[j] - bid[at])
                path.append((t[j], value))
                if t[j] < end:
                    for p, take in enumerate((1, 2)):
                        if action_hits[p] is None and (value >= take * risk or value <= -risk):
                            action_hits[p] = (t[j], value, "TAKE" if value >= take * risk else "STOP")
                last = j
            known = observed and end < coverage and end - t[last] <= GAP
            if known:
                underwater = sum(y[0] - x[0] for x, y in zip(path, path[1:]) if x[1] < 0)
                if path[-1][1] < 0:
                    underwater += end - path[-1][0]
                gain1 = next((i for i, (_, v) in enumerate(path) if v >= risk), None)
                returned = any(v <= 0 for _, v in path[gain1 + 1:]) if gain1 is not None else None
                metric.update(terminal_R=float(Fraction(path[-1][1], risk)),
                              mfe_R=float(Fraction(max(v for _, v in path), risk)),
                              mae_R=float(Fraction(min(v for _, v in path), risk)),
                              time_underwater_fraction=float(Fraction(underwater, H)),
                              gain1_reached=float(gain1 is not None),
                              return_through_zero_after_gain1=float(returned) if returned is not None else np.nan,
                              retention_after_gain1=float(2 * path[-1][1] >= risk) if gain1 is not None else np.nan)
                for name, sign, numerator in zip(bands, [1, 1, 1, -1, -1, -1], [1, 2, 4, 1, 2, 4]):
                    crossing = next((stamp for stamp, v in path[1:] if 2 * sign * v >= numerator * risk), None)
                    metric["first_" + name + "_seconds"] = float(Fraction(crossing - now, NS)) if crossing is not None else np.nan
        for p, take in enumerate((1, 2)):
            hit = action_hits[p]
            if hit is None and known:
                hit = (end, path[-1][1], "TIMEOUT")
            action_event = hit[2] if hit is not None else "UNKNOWN"
            seconds = float(Fraction(hit[0] - now, NS)) if hit is not None else np.nan
            time_bin = int(seconds > 60) + int(seconds > 180) if action_event in ("TAKE", "STOP") else -1
            state = (time_bin if action_event == "TAKE" else 3 + time_bin if action_event == "STOP" else 6) if known else -1
            row = dict(action_id=ACTION_IDS[direction * 2 + p], physical_side=side,
                       risk_nano=risk, risk_per_oz=float(Fraction(risk, NS)),
                       take_R=take, stop_R=1, horizon=300, release_ns=end,
                       origin_eligible=eligible, full_horizon_known=known,
                       clean_status="COMPLETE" if hit else "CENSORED" if eligible else "INELIGIBLE",
                       clean_action_event=action_event, clean_event=action_event if known else "UNKNOWN",
                       clean_state_index=state, clean_time_bin=time_bin if known else -1,
                       clean_reward_R=float(Fraction(hit[1], risk)) if hit else np.nan,
                       clean_reward_usd_oz=float(Fraction(hit[1], NS)) if hit else np.nan,
                       clean_exit_ns=hit[0] if hit else -1, clean_event_seconds=seconds,
                       **metric, **economic(side, take))
            rows.append(row)
    return rows


def _compare_features(observed, expected):
    columns = [c for c in observed if c.startswith("x_place_") or c == "place_bin_nano"]
    left = observed.set_index("origin_id").sort_index()
    right = expected.set_index("origin_id").sort_index()
    if list(left.index) != list(right.index):
        raise AssertionError("Place feature identities differ")
    for c in columns:
        if not np.allclose(left[c], right[c], rtol=0, atol=1e-10, equal_nan=True):
            raise AssertionError("Place prefix/poison difference: " + c)
    return len(columns)


def verify_prepared(input_dir):
    input_dir = Path(input_dir)
    manifest = read(input_dir / "manifest.json")
    protocol = read(input_dir / "protocol.json")
    for name, sha in manifest["artifacts"].items():
        check_hash(input_dir / name, sha)
    for name, sha in protocol["implementation"].items():
        check_hash(Path(__file__).parent / name, sha)
    frame = pd.read_parquet(input_dir / "observations.parquet")
    if frame.duplicated(["origin_id", "action_id"]).any():
        raise AssertionError("Duplicate physical action rows")
    groups = frame.groupby("origin_id", sort=False)
    if not groups.size().eq(4).all():
        raise AssertionError("Every admitted origin must retain four actions")
    if not groups.action_id.apply(lambda x: set(x) == set(ACTION_IDS)).all():
        raise AssertionError("Unexpected action vocabulary")
    if not frame.release_ns.eq(frame.t_ns + H).all():
        raise AssertionError("Clean target feedback matures before full H")
    unknown = ~frame.full_horizon_known
    if not frame.loc[unknown, "clean_state_index"].eq(-1).all():
        raise AssertionError("Unknown path encoded as a market class")
    if not frame.loc[unknown, "terminal_R"].isna().all():
        raise AssertionError("Unknown full path contains invented value")
    censored = frame.economic_status.eq("CENSORED")
    if not frame.loc[censored, "economic_reward_R"].isna().all():
        raise AssertionError("Unknown economic obligation assigned reward")
    known_economic = frame.economic_status.isin(["COMPLETE", "EMPTY"])
    if not (frame.loc[known_economic, "economic_release_ns"] >= frame.loc[known_economic, "release_ns"]).all():
        raise AssertionError("Economic feedback matures before clean horizon")
    complete = frame.economic_status.eq("COMPLETE")
    if not (frame.loc[complete, "economic_release_ns"] >= frame.loc[complete, "economic_exit_ns"]).all():
        raise AssertionError("Economic feedback used before executed exit")

    receipts = manifest["receipts"]
    history_receipts = [r for r in receipts if r["place"]["history_dates"]]
    prefix_dates = {r["date"] for r in ([history_receipts[0], history_receipts[-1]] if history_receipts else receipts[:1])}
    checked_sources = {}
    target_samples = []
    prefix_checks = []
    merged = []
    for receipt in receipts:
        day = receipt["date"]
        day_dir = input_dir / "days" / day
        check_hash(day_dir / "observations.parquet", receipt["observations_sha256"])
        check_hash(day_dir / "place_state.pkl", receipt["state_sha256"])
        daily = pd.read_parquet(day_dir / "observations.parquet")
        merged.append(daily)
        for name, sha in receipt["source_hashes"].items():
            if name not in checked_sources:
                checked_sources[name] = check_hash(name, sha)
            elif checked_sources[name] != sha:
                raise AssertionError("Conflicting source hash receipts")
        q = pd.read_parquet(Path(receipt["source"]) / "quotes.parquet",
                            columns=["available_ns", "bid_nano", "ask_nano", "valid", "epoch"])
        origins = daily.drop_duplicates("origin_id").sort_values("t_ns")
        indices = sorted(set([len(origins) // 4, 3 * len(origins) // 4]))
        qt = q.available_ns.to_numpy(np.int64)
        for index in indices:
            origin = origins.iloc[index].to_dict()
            t = int(origin["t_ns"])
            start = max(0, int(np.searchsorted(qt, t, side="right")) - 1)
            stop = int(np.searchsorted(qt, t + H + PENDING, side="right"))
            expected = reference_origin(q.iloc[start:stop], origin, receipt["coverage_end_ns"])
            actual = daily[daily.origin_id.eq(origin["origin_id"])].set_index("action_id")
            for action in expected:
                for key, value in action.items():
                    if key == "action_id":
                        if value not in actual.index:
                            raise AssertionError("Missing sampled action identity")
                        continue
                    _assert_equal(actual.loc[action["action_id"], key], value,
                                  f"{origin['origin_id']} {action['action_id']} {key}")
            target_samples.append(dict(origin_id=origin["origin_id"], date=day, source_updates=stop-start,
                                       actions=4, full_horizon_known=expected[0]["full_horizon_known"]))
        if day in prefix_dates:
            from .place import extract_place_features
            one = origins.iloc[[len(origins) // 2]].copy()
            t = int(one.t_ns.iloc[0])
            stop = min(len(q), int(np.searchsorted(qt, t, side="right")) + 1)
            prefix = q.iloc[:stop].copy()
            history = []
            for prior in receipt["place"]["history_dates"]:
                path = input_dir / "days" / prior / "place_state.pkl"
                with path.open("rb") as stream:
                    history.append((prior, pickle.load(stream)))
            rebuilt, _, _ = extract_place_features(prefix, one, current_date=day,
                                                   contract=str(one.symbol.iloc[0]), history_days=history)
            count = _compare_features(one, rebuilt)
            poison = prefix.copy()
            future = poison.available_ns > t
            if not future.any():
                raise AssertionError("Prefix poison needs one post-origin publication")
            poison.loc[future, "bid_nano"] += 100 * NS
            poison.loc[future, "ask_nano"] += 100 * NS
            poisoned, _, _ = extract_place_features(poison, one, current_date=day,
                                                    contract=str(one.symbol.iloc[0]), history_days=history)
            _compare_features(rebuilt, poisoned)
            prefix_checks.append(dict(date=day, origin_id=one.origin_id.iloc[0], checked_features=count,
                                      prefix_updates=len(prefix), future_shift_usd_oz=100., exact=True))
        print(json.dumps(dict(stage="verify_targets", date=day, sampled_origins=len(indices))), flush=True)
    concat = pd.concat(merged, ignore_index=True).sort_values(["t_ns", "action_id"]).reset_index(drop=True)
    if not concat.equals(frame.sort_values(["t_ns", "action_id"]).reset_index(drop=True)):
        raise AssertionError("Combined prepared table differs from per-day artifacts")
    return dict(status="VERIFIED", observations=len(frame), origins=frame.origin_id.nunique(),
                source_hashes_checked=len(checked_sources), target_samples=target_samples,
                sampled_actions=4*len(target_samples), place_prefix_future_poison=prefix_checks,
                target_reference="Independent Python integer/Fraction oracle; 25% and 75% origin per date",
                prepared_manifest_sha256=digest(input_dir / "manifest.json")), frame


def _softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _transformed(frame, transform):
    values = frame[transform["columns"]].to_numpy(float)
    missing = ~np.isfinite(values)
    filled = np.where(missing, np.asarray(transform["median"]), values)
    standardized = (filled - np.asarray(transform["mean"])) / np.asarray(transform["std"])
    return np.concatenate([np.minimum(8., np.maximum(-8., standardized)), missing.astype(float)], axis=1)


def _previous_weekday(value):
    d = date.fromisoformat(value) - timedelta(days=1)
    while d.weekday() > 4:
        d -= timedelta(days=1)
    return str(d)


def _verify_adaptation(f, pred, receipts, config):
    expected_recent = {k: pred["sequence__q_" + k].copy() for k in ("clean", "economic")}
    expected_static = {k: v.copy() for k, v in expected_recent.items()}
    metadata = f.drop_duplicates("date").set_index("date")
    first = f.drop_duplicates(["episode_id", "action_id"], keep="first")
    first = first.loc[~first.excluded_main & first.split.ne("train")]
    pools = {(action, phase): first.loc[first.action_id.eq(action) & first.phase.eq(phase)]
             for action in ACTION_IDS for phase in ("DRIVE", "COUNTER")}
    if receipts.duplicated(["row_index", "kind"]).any():
        raise AssertionError("Duplicate adaptive feedback receipts")
    expected_count = 2 * int((f.split.ne("train") & ~f.excluded_main).sum())
    if len(receipts) != expected_count:
        raise AssertionError("Missing adaptive evaluation receipts")
    largest_delta_error = 0.
    changed = 0
    for row in receipts.itertuples(index=False):
        i = int(row.row_index)
        current = f.loc[i]
        if current.origin_id != row.origin_id or current.action_id != row.action_id or int(current.t_ns) != row.t_ns:
            raise AssertionError("Adaptive receipt row identity drift")
        pool = pools[(current.action_id, current.phase)]
        prev = _previous_weekday(current.date)
        allowed = [current.date]
        if prev in metadata.index and not metadata.loc[prev, "excluded_main"] and metadata.loc[prev, "symbol"] == current.symbol:
            allowed.append(prev)
        release = "release_ns" if row.kind == "clean" else "economic_release_ns"
        target = row.kind + "_reward_R"
        eligible = pool.loc[pool.date.isin(allowed) & pool.symbol.eq(current.symbol)
                            & pool.episode_id.ne(current.episode_id) & pool[release].gt(0)
                            & pool[release].lt(int(current.t_ns)) & np.isfinite(pool[target])]
        if row.kind == "clean":
            eligible = eligible.loc[eligible.full_horizon_known]
        membership = hashlib.sha256(",".join(str(x) for x in eligible.index).encode()).hexdigest()
        if membership != row.membership_sha256 or len(eligible) != row.count:
            raise AssertionError("Recent feedback membership differs from causal source selection")
        maximum = int(eligible[release].max()) if len(eligible) else -1
        if maximum != row.max_feedback_ns or maximum >= current.t_ns:
            raise AssertionError("Future or different feedback maturity in adaptive receipt")
        change = len(eligible) >= config["minimum_episodes"]
        if bool(row.changed) != change:
            raise AssertionError("Adaptive minimum support gate mismatch")
        delta = 0.
        if change:
            delta = float((eligible[target].to_numpy() - pred["sequence__q_" + row.kind][eligible.index]).sum()
                          / (len(eligible) + config["prior_episodes"]))
            changed += 1
        _assert_equal(row.delta, delta, "adaptive residual delta")
        largest_delta_error = max(largest_delta_error, abs(row.delta-delta))
        expected_recent[row.kind][i] += delta
        static = pool.loc[pool.split.eq("validation") & pool[release].gt(0)
                          & pool[release].lt(int(current.t_ns)) & np.isfinite(pool[target])]
        if row.kind == "clean":
            static = static.loc[static.full_horizon_known]
        if current.split != "test":
            static = static.iloc[:0]
        static_delta = 0.
        if len(static) >= config["minimum_episodes"]:
            static_delta = float((static[target].to_numpy() - pred["sequence__q_" + row.kind][static.index]).sum()
                                 / (len(static) + config["prior_episodes"]))
        if len(static) != row.static_count:
            raise AssertionError("Static calibration support count differs")
        _assert_equal(row.static_delta, static_delta, "static residual delta")
        expected_static[row.kind][i] += static_delta
    errors = {}
    for variant, values in (("sequence_recent2", expected_recent), ("sequence_static_cal", expected_static)):
        for kind in values:
            key = variant + "__q_" + kind
            error = float(np.max(np.abs(pred[key] - values[kind])))
            if error > 2e-11:
                raise AssertionError("Adaptive mean reconstruction error: " + key)
            errors[key] = error
        for head in ("path", "retention"):
            if not np.array_equal(pred[variant + "__" + head], pred["sequence__" + head]):
                raise AssertionError("Residual adapter changed a frozen probability head")
    return dict(receipts=len(receipts), changed_receipts=changed, membership_and_maturity_exact=True,
                maximum_delta_error=largest_delta_error, prediction_errors=errors,
                first_feedback_rule="First issued origin per episode/action, then phase stratification")


def _slot_population(f, spacing):
    origins = f.drop_duplicates("origin_id")
    ids = []
    for _, group in origins.loc[~origins.excluded_main].groupby("date", sort=True):
        next_time = -1
        for row in group.sort_values("t_ns").itertuples(index=False):
            if int(row.t_ns) >= next_time:
                ids.append(row.origin_id)
                next_time = int(row.t_ns) + spacing * NS
    return f.loc[f.origin_id.isin(ids) & f.split.isin(["validation", "test"])]


def _verify_policy(f, pred, trace, metrics, config):
    population = _slot_population(f, config["decision_spacing_seconds"])
    origin_groups = {oid: g for oid, g in population.groupby("origin_id", sort=False)}
    variants = sorted({key.split("__")[0] for key in pred})
    expected_model = {}
    for variant in variants:
        blocked = set()
        for oid, group in origin_groups.items():
            first = group.iloc[0]
            if first.date in blocked:
                continue
            scores = pred[variant + "__q_economic"][group.index]
            best = int(group.index[int(np.argmax(scores))])
            chosen = best if float(scores.max()) > config["minimum_predicted_economic_R"] else None
            expected_model[(variant, oid)] = chosen
            if chosen is not None and f.loc[chosen, "economic_status"] not in ("COMPLETE", "EMPTY"):
                blocked.add(first.date)
    model = trace.loc[trace.control.eq("model")]
    if len(model) != len(expected_model) or model.duplicated(["variant", "origin_id"]).any():
        raise AssertionError("Primary policy omitted/duplicated causal decision slots")
    for row in model.itertuples(index=False):
        key = (row.variant, row.origin_id)
        if key not in expected_model:
            raise AssertionError("Model replay uses an inadmissible slot")
        chosen = expected_model[key]
        expected_action = f.loc[chosen, "action_id"] if chosen is not None else "WAIT"
        if row.action_id != expected_action:
            raise AssertionError("Primary threshold/action argmax differs")

    unknown_followups = []
    for (variant, control), group in trace.groupby(["variant", "control"], sort=False):
        blocked = set()
        previous_exit = {}
        for row in group.itertuples(index=False):
            if row.origin_id not in origin_groups:
                raise AssertionError("Trace row outside predetermined causal slots")
            candidates = origin_groups[row.origin_id]
            if row.date in blocked:
                unknown_followups.append(dict(variant=variant, control=control, origin_id=row.origin_id))
            if row.action_id == "WAIT":
                if row.selected or row.economic_status != "WAIT" or row.economic_reward_usd_oz != 0:
                    raise AssertionError("WAIT trace acquired a position/reward")
                continue
            selected = candidates.loc[candidates.action_id.eq(row.action_id)]
            if len(selected) != 1 or not row.selected:
                raise AssertionError("Trace action unavailable at the saved origin")
            index = int(selected.index[0]); actual = selected.iloc[0]
            for column in ("economic_status", "economic_reward_R", "economic_reward_usd_oz",
                           "clean_reward_R", "clean_reward_usd_oz", "economic_entry_ns", "economic_exit_ns"):
                _assert_equal(getattr(row, column), actual[column], "policy " + column)
            if variant != "fixed":
                _assert_equal(row.predicted_economic_R, float(pred[variant + "__q_economic"][index]), "policy action q")
                choice = expected_model[(variant, row.origin_id)]
                if choice is None:
                    raise AssertionError("Matched side control traded a model-WAIT origin")
                if actual.take_R != f.loc[choice, "take_R"]:
                    raise AssertionError("Matched control changes the exit plan")
            if control.startswith("always_LONG") and actual.physical_side != 1:
                raise AssertionError("LONG control has wrong physical side")
            if control.startswith("always_SHORT") and actual.physical_side != -1:
                raise AssertionError("SHORT control has wrong physical side")
            if control == "with_leg" and actual.physical_side != actual.side:
                raise AssertionError("With-leg control has wrong side")
            if control == "against_leg" and actual.physical_side != -actual.side:
                raise AssertionError("Against-leg control has wrong side")
            if control.startswith("random_side"):
                expected_side = 1 if int(hashlib.sha256(row.origin_id.encode()).hexdigest()[:8], 16) % 2 else -1
                if actual.physical_side != expected_side:
                    raise AssertionError("Seeded random-side control mismatch")
            if int(row.economic_entry_ns) >= 0 and row.date in previous_exit and row.economic_entry_ns <= previous_exit[row.date]:
                raise AssertionError("Completed positions overlap within a policy stream")
            if row.economic_status == "COMPLETE":
                previous_exit[row.date] = int(row.economic_exit_ns)
            elif row.economic_status != "EMPTY":
                blocked.add(row.date)

    # All-slot fixed controls must retain every slot until their own unknown
    # obligation. Selection cannot silently condition on future knownness.
    for control in ACTION_IDS + ("always_LONG_1r", "always_SHORT_1r", "random_side_1r"):
        observed = trace.loc[trace.variant.eq("fixed") & trace.control.eq(control)]
        want = []
        blocked = set()
        for oid, group in origin_groups.items():
            first = group.iloc[0]
            if first.date in blocked:
                continue
            if control in ACTION_IDS:
                selected = group.loc[group.action_id.eq(control)].iloc[0]
            else:
                side = 1 if control == "always_LONG_1r" else -1 if control == "always_SHORT_1r" else (
                    1 if int(hashlib.sha256(oid.encode()).hexdigest()[:8], 16) % 2 else -1)
                selected = group.loc[group.physical_side.eq(side) & group.take_R.eq(1)].iloc[0]
            want.append(oid)
            if selected.economic_status not in ("COMPLETE", "EMPTY"):
                blocked.add(first.date)
        if observed.origin_id.tolist() != want:
            raise AssertionError("Fixed control omitted or added a causal slot")

    checked_metrics = 0
    for item in metrics["policy_metrics"]:
        group = trace.loc[trace.variant.eq(item["variant"]) & trace.control.eq(item["control"]) & trace.split.eq(item["split"])]
        traded = group.loc[group.selected]
        unresolved = ~traded.economic_status.isin(["COMPLETE", "EMPTY"])
        complete = not unresolved.any()
        if bool(item["complete_replay"]) != complete or item["unresolved"] != int(unresolved.sum()):
            raise AssertionError("Unresolved policy obligation disappeared from headline metrics")
        if item["decision_rows"] != len(group) or item["selected"] != len(traded):
            raise AssertionError("Policy count mismatch")
        if complete:
            _assert_equal(item["economic_total_usd_oz"], float(traded.economic_reward_usd_oz.sum()), "policy aggregate")
            curve = np.r_[0., traded.economic_reward_usd_oz.cumsum().to_numpy()]
            dd = float(np.max(np.maximum.accumulate(curve) - curve))
            _assert_equal(item["max_realized_drawdown_usd_oz"], dd, "realized drawdown")
        elif item["economic_total_usd_oz"] is not None or item["max_realized_drawdown_usd_oz"] is not None:
            raise AssertionError("Incomplete replay claimed a known total or drawdown")
        checked_metrics += 1
    if unknown_followups:
        raise AssertionError(f"Policy streams continue after unresolved obligation: {unknown_followups[:3]}")
    return dict(causal_slot_origins=len(origin_groups), model_decisions=len(model), trace_rows=len(trace),
                policy_metric_rows_checked=checked_metrics, fixed_spacing_seconds=config["decision_spacing_seconds"],
                threshold_R=config["minimum_predicted_economic_R"], unresolved_obligations_preserved=True)


def _cross_head_coherence(f, pred):
    """Diagnostics only: separately fitted heads have no such guarantee."""
    test = f.loc[f.split.eq("test") & ~f.excluded_main]
    rows = []
    for variant in sorted({key.split("__")[0] for key in pred}):
        path = pred[variant + "__path"]
        retention = pred[variant + "__retention"]
        indices = test.index[test.take_R.eq(1)].to_numpy()
        delta = path[indices, :3].sum(1) - (1-retention[indices, 0])
        rows.append(dict(variant=variant, constraint="P(TAKE1) <= P(fullH gain1)",
                         comparisons=len(delta), violations=int((delta > 1e-12).sum()),
                         maximum_excess=float(max(0., delta.max()))))
        left = test.loc[test.take_R.eq(1)].set_index(["origin_id", "physical_side"])
        right = test.loc[test.take_R.eq(2)].set_index(["origin_id", "physical_side"]).reindex(left.index)
        i = left.index
        # Preserve dataframe row indices explicitly; index above addresses the
        # physical action identities, not the saved prediction row numbers.
        a = test.loc[test.take_R.eq(1)].set_index(["origin_id", "physical_side"])
        b = test.loc[test.take_R.eq(2)].set_index(["origin_id", "physical_side"])
        lookup = f.reset_index().set_index(["origin_id", "physical_side", "take_R"])["index"]
        ix1 = np.array([int(lookup.loc[(oid, side, 1)]) for oid, side in i], dtype=int)
        ix2 = np.array([int(lookup.loc[(oid, side, 2)]) for oid, side in i], dtype=int)
        d = np.cumsum(path[ix2, :3], axis=1) - np.cumsum(path[ix1, :3], axis=1)
        rows.append(dict(variant=variant, constraint="P(TAKE2 by t) <= P(TAKE1 by t)",
                         comparisons=int(d.size), violations=int((d > 1e-12).sum()),
                         maximum_excess=float(max(0., d.max()))))
    return rows


def verify_study(study_dir, prepared):
    study_dir = Path(study_dir)
    manifest = read(study_dir / "manifest.json")
    for name, sha in manifest["artifacts"].items():
        check_hash(study_dir / name, sha)
    protocol = read(study_dir / "protocol.json")
    for name, sha in protocol["implementation"].items():
        check_hash(Path(__file__).parent / name, sha)
    f = pd.read_parquet(study_dir / "observations.parquet")
    if not f.equals(prepared.sort_values(["t_ns", "action_id"]).reset_index(drop=True)):
        raise AssertionError("Study X/Y differs from verified prepared source")
    cfg = protocol["config"]
    cutoff = int(protocol["train_cutoff_ns"])
    train = f.split.eq("train") & ~f.excluded_main & f.full_horizon_known & f.release_ns.lt(cutoff)
    econ = f.split.eq("train") & ~f.excluded_main & f.economic_status.isin(["COMPLETE", "EMPTY"])
    econ &= f.economic_release_ns.gt(0) & f.economic_release_ns.lt(cutoff)
    if int(f.loc[train, "release_ns"].max()) != protocol["max_training_clean_release_ns"]:
        raise AssertionError("Training clean cutoff receipt differs")
    if int(f.loc[econ, "economic_release_ns"].max()) != protocol["max_training_economic_release_ns"]:
        raise AssertionError("Training economic cutoff receipt differs")
    expected_retention = np.full(len(f), -1, int)
    known = f.full_horizon_known.to_numpy(bool)
    hit = known & np.isfinite(f.first_gain_1_seconds)
    expected_retention[known & ~hit] = 0
    expected_retention[hit] = (1 + 2*f.return_through_zero_after_gain1[hit] + f.retention_after_gain1[hit]).to_numpy(int)
    if not np.array_equal(expected_retention, f.retention_state_index):
        raise AssertionError("Joint retention class does not encode observed shadow path")
    with np.load(study_dir / "predictions.npz") as source:
        pred = {k: source[k] for k in source.files}
    models = read(study_dir / "models.json")
    max_error = 0.
    reconstructed = []
    for variant, actions in models.items():
        for action, model in actions.items():
            mask = f.action_id.eq(action)
            fit_mask = mask & train
            econ_mask = mask & econ
            transform = model["transform"]
            if transform["columns"] != protocol["groups"][variant]:
                raise AssertionError("Saved model features disagree with protocol")
            if any(not c.startswith("x_") or c.startswith("future_") for c in transform["columns"]):
                raise AssertionError("Outcome or administrative target entered X")
            raw = f.loc[fit_mask, transform["columns"]].to_numpy(float)
            medians = np.array([np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.
                                for column in raw.T])
            filled = np.where(np.isfinite(raw), raw, medians)
            std = filled.std(0); std[std < 1e-6] = 1.
            for name, expected in (("median", medians), ("mean", filled.mean(0)), ("std", std)):
                if not np.allclose(transform[name], expected, rtol=0, atol=2e-11):
                    raise AssertionError("Transform was not fitted on admitted training rows only")
            x = _transformed(f.loc[mask], transform)
            a = np.c_[x, np.ones(len(x))]
            for head in ("path", "retention"):
                theta = np.asarray(model[head + "_theta"], float)
                expected = _softmax(a @ theta)
                actual = pred[variant + "__" + head][mask]
                error = float(np.max(np.abs(actual - expected)))
                max_error = max(max_error, error)
                if error > 2e-11:
                    raise AssertionError("Saved probability reconstruction mismatch")
            for kind, fit in (("clean", fit_mask), ("economic", econ_mask)):
                theta = np.asarray(model["mean_" + kind], float)
                expected = a @ theta
                error = float(np.max(np.abs(pred[variant + "__q_" + kind][mask] - expected)))
                max_error = max(max_error, error)
                if error > 2e-11:
                    raise AssertionError("Saved action-mean reconstruction mismatch")
                xt = _transformed(f.loc[fit], transform)
                at = np.c_[xt, np.ones(len(xt))]
                y = f.loc[fit, kind + "_reward_R"].to_numpy()
                gradient = at.T @ (at @ theta - y) / len(y)
                gradient[:-1] += cfg["model"]["coefficient_l2"] * theta[:-1]
                if np.max(np.abs(gradient)) > 1e-7:
                    raise AssertionError("Conditional mean does not solve stated ridge objective")
            reconstructed.append(dict(variant=variant, action_id=action, predicted_rows=int(mask.sum()),
                                      clean_training_rows=int(fit_mask.sum()), economic_training_rows=int(econ_mask.sum())))
    for action in ACTION_IDS:
        mask = f.action_id.eq(action)
        for head, target, k in (("path", "clean_state_index", 7), ("retention", "retention_state_index", 5)):
            counts = np.bincount(f.loc[train & mask, target].to_numpy(int), minlength=k)
            expected = (counts+1/k)/(counts.sum()+1)
            if not np.allclose(pred["frequency__" + head][mask], expected, rtol=0, atol=2e-14):
                raise AssertionError("Frequency probability baseline mismatch")
        for kind, fit in (("clean", train), ("economic", econ)):
            value = float(f.loc[mask & fit, kind + "_reward_R"].mean())
            if not np.allclose(pred["frequency__q_" + kind][mask], value, rtol=0, atol=2e-14):
                raise AssertionError("Frequency value baseline mismatch")
    for key, values in pred.items():
        if not np.isfinite(values).all() or len(values) != len(f):
            raise AssertionError("Nonfinite or misaligned predictions: " + key)
        if key.endswith(("__path", "__retention")):
            if values.min() < 0 or not np.allclose(values.sum(1), 1., rtol=0, atol=2e-14):
                raise AssertionError("Invalid probability normalization")
    adaptation = _verify_adaptation(f, pred, pd.read_parquet(study_dir / "adaptation.parquet"), cfg["adaptation"])
    policy = _verify_policy(f, pred, pd.read_parquet(study_dir / "policy_trace.parquet"),
                            read(study_dir / "metrics.json"), cfg["policy"])
    return dict(status="VERIFIED", model_reconstructions=reconstructed, maximum_prediction_error=max_error,
                adaptation=adaptation, policy=policy, cross_head_diagnostics=_cross_head_coherence(f, pred),
                cross_head_boundary="Separate action/retention heads do not enforce all cross-head implications",
                study_manifest_sha256=digest(study_dir / "manifest.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--study")
    ap.add_argument("--out")
    args = ap.parse_args()
    report, frame = verify_prepared(ROOT / args.input)
    if args.study:
        report["study"] = verify_study(ROOT / args.study, frame)
    destination = Path(args.out) if args.out else (ROOT / (args.study or args.input) / "independent_verification.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(status=report["status"], report=str(destination))), flush=True)


if __name__ == "__main__":
    main()
