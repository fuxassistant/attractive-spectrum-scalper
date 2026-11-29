"""Test native context at actual legacy entries against the unchanged shadow actor."""
import argparse
from datetime import datetime, timezone
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .legacy import RESULT, SCRATCH
from .legacy_gc import DEST
from .weekly import scores


TRACE = ["available_ms", "intended_position", "previous_position", "position",
         "predicted_advantage", "phase", "fill_price", "fill_ms"]
GEOMETRY = ["direction", "reverse", "advantage", "phase", "clock_sin", "clock_cos", "history_count"]
RENKO = ["unit", "history_rises", "turn", "tempo", "last8", "range15", "dwell_share",
         "vol_share", "vw_gap", "vw_sig", "vw_lon", "dwell_offset", "dwell_visits",
         "dwell_dwell_now", "dwell_approach", "volume_offset", "volume_visits",
         "volume_dwell_now", "volume_approach"]
FLOW = ["spread_now", "book_now", "book10", "book_change", "log_depth", "updates5"] + [
    f"w{w}_{key}" for w in (15, 60, 300)
    for key in ("contracts", "net", "efficiency", "flips", "impact", "signed", "spread_churn")]
SIGNED = ["vw_gap", "vw_lon", "volume_offset", "dwell_offset", "book_now", "book10", "book_change"] + [
    f"w{w}_{key}" for w in (15, 60, 300) for key in ("net", "efficiency", "impact", "signed")]
SPLITS = (("cal", "2026-04-01", "2026-05-31"), ("test", "2026-06-01", "2026-09-01"),
          ("september_common", "2026-09-02", "2026-09-10"))


def episodes(part):
    # Price the command episodes, retaining missing executions. The unconditional
    # actor continues internally even when the secondary filter abstains.
    rows = []
    clock = part.available_ms.to_numpy()
    side = part.intended_position.to_numpy(int)
    previous = np.r_[int(part.previous_position.iloc[0]), side[:-1]]
    changes = np.flatnonzero(side != previous)
    for j, start in enumerate(changes):
        sign = side[start]
        if not sign:
            continue
        first = part.iloc[start]
        intraday = j + 1 < len(changes)
        last = part.iloc[changes[j + 1]] if intraday else first
        count = int(np.sum(side[changes[:j]] != 0))
        known = (intraday and first.dec_seg >= 0 and last.dec_seg >= 0 and
                 first.fill_seg == first.dec_seg and last.fill_seg == last.dec_seg and
                 first.fill_seg == last.fill_seg)
        entry = first.fill_ask if sign > 0 else first.fill_bid
        leave = last.fill_bid if sign > 0 else last.fill_ask
        usd = sign * (leave - entry) if known else np.nan
        close_ms = int(last.available_ms + 100) if intraday else int(clock[-1] + 100)
        angle = 2 * np.pi * (int(first.available_ms) % 86400000) / 86400000
        rows.append(dict(day=first.day, signal=int(first.available_ms), known_ms=close_ms,
                         direction=sign, reverse=int(previous[start] != 0),
                         advantage=first.predicted_advantage, phase=first.phase,
                         clock_sin=np.sin(angle), clock_cos=np.cos(angle), history_count=count,
                         payout=usd, entry=entry, leave=leave if known else np.nan))
    return rows


def build(key):
    tape = pd.read_parquet(DEST / "schedule.parquet")
    paths = sorted((SCRATCH / key / "weeks").glob("*/enriched_adaptive_decisions.parquet"))
    trace = pd.concat([pd.read_parquet(p, columns=TRACE) for p in paths])
    joined = tape.merge(trace, on="available_ms", validate="one_to_one")
    rec = [item for _, part in joined.groupby("day", sort=False) for item in episodes(part)]
    panel = pd.DataFrame(rec).sort_values("signal").reset_index(drop=True)
    src = RESULT.parents[1] / "sixhour_flow"
    event_files = sorted((src / "events").glob("*.parquet"))
    fix = src / "july03/events.parquet"
    if fix.exists() and all(p.stem != "2026-07-03" for p in event_files):
        event_files.append(fix)
    cols = ["date", "decision_ns", "side", *RENKO, *FLOW]
    fields = pd.concat([pd.read_parquet(p, columns=cols) for p in event_files]).sort_values("decision_ns")
    panel["decision_ns"] = panel.signal * 1000000
    fields["native_ns"] = fields.decision_ns
    features = pd.merge_asof(panel, fields.rename(columns={"date": "day"}), on="decision_ns", by="day",
                             tolerance=300000000000, direction="backward", allow_exact_matches=False)
    features["age"] = (features.decision_ns - features.native_ns) / 1e9
    assert features.age.dropna().between(0, 300).all()
    features["visible"] = features.age.notna().astype(int)
    features["align"] = features.direction * features.side
    for col in SIGNED:
        features[col] = features[col] * features["align"]
    return features, sorted(joined.day.unique())


def fit(train, test, fields):
    # Weight days equally. Clip the observable covariates using train-only limits.
    x = train[fields].to_numpy(float)
    z = test[fields].to_numpy(float)
    keep = np.isfinite(x).any(axis=0)
    x, z = x[:, keep], z[:, keep]
    median = np.nanmedian(x, axis=0)
    x, z = np.where(np.isfinite(x), x, median), np.where(np.isfinite(z), z, median)
    low, high = np.quantile(x, [0.01, 0.99], axis=0)
    x, z = np.clip(x, low, high), np.clip(z, low, high)
    scale = np.maximum(x.std(axis=0), .0001)
    x, z = (x - median) / scale, (z - median) / scale
    size = train.groupby("day").day.transform("size").to_numpy()
    w = len(size) / (train.day.nunique() * size)
    model = Ridge(alpha=80.).fit(x, train.payout, sample_weight=w)
    forecast = model.predict(z)
    return forecast, np.quantile(model.predict(x), .25)


def evaluate(frame, dates, output):
    options = {"shadow": GEOMETRY, "coverage": GEOMETRY + ["visible", "age"],
               "renko_poi": GEOMETRY + ["visible", "age", "align"] + RENKO,
               "flow_poi": GEOMETRY + ["visible", "age", "align"] + RENKO + FLOW}
    later = frame[frame.day >= "2026-04-01"].copy()
    daily, evidence = [], []
    for clock in ("frozen", "weekly", "daily"):
        if clock == "frozen":
            bucket = pd.Series("2026-04-01", index=later.index)
        elif clock == "daily":
            bucket = later.day
        else:
            bucket = pd.to_datetime(later.day).dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")
        decisions = []
        for start, group in later.groupby(bucket, sort=True):
            lo = (pd.Timestamp(start) - pd.Timedelta(days=120)).date().isoformat()
            at = pd.Timestamp(start, tz="UTC").value // 1000000
            past = frame[(frame.day >= lo) & (frame.known_ms < at) & frame.payout.notna()]
            if len(past) < 50:
                continue
            s = group[["day", "signal", "payout", "visible"]].copy()
            s["all"] = 1
            for name, fields in options.items():
                pred, threshold = fit(past, group, fields)
                s[name + "_positive"] = pred > 0
                s[name + "_q25"] = pred >= threshold
                evidence.extend(dict(clock=clock, model=name, signal=int(t), forecast=v,
                                     q25=threshold, latest_response=int(past.known_ms.max()))
                                for t, v in zip(group.signal, pred))
            decisions.append(s)
        chosen = pd.concat(decisions).sort_values("signal")
        for policy in ["all"] + [k + suffix for k in options for suffix in ("_positive", "_q25")]:
            subset = chosen[chosen[policy].astype(bool)]
            for date in dates:
                if date < "2026-04-01":
                    continue
                p = subset.loc[subset.day == date, "payout"]
                daily.append(dict(day=date, clock=clock, policy=policy, opens=len(p),
                                  unresolved=p.isna().sum(), net=p.sum() if p.notna().all() else np.nan))
    account = pd.DataFrame(daily)
    account.to_csv(output / "residual_daily.csv", index=False)
    predictions = pd.DataFrame(evidence)
    assert (predictions.latest_response < predictions.signal).all()
    predictions.to_parquet(output / "residual_predictions.parquet", index=False)
    rows = []
    for (clock, policy), d in account.groupby(["clock", "policy"]):
        for split, a, b in SPLITS:
            sub = d[d.day.between(a, b)].set_index("day")
            sub.index = pd.to_datetime(sub.index)
            rows.append(dict(clock=clock, policy=policy, split=split, unresolved=sub.unresolved.sum(),
                             **scores(sub.net, sub.opens)))
    pd.DataFrame(rows).to_csv(output / "residual_scores.csv", index=False)


def run(key, until):
    output = RESULT / key
    if (output / "residual_scores.csv").exists():
        return
    while not (output / "metrics.csv").exists() or not (DEST / "schedule.parquet").exists():
        if datetime.now(timezone.utc) >= until:
            return
        time.sleep(25)
    frame, dates = build(key)
    frame.to_parquet(output / "residual_episodes.parquet", index=False)
    with threadpool_limits(limits=1):
        evaluate(frame, dates, output)
    print(key, len(frame), "episodes", frame.visible.sum(), "native contexts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", required=True)
    args = parser.parse_args()
    for scenario in ("seed31_oneway0.1", "seed31_oneway0.225"):
        run(scenario, datetime.fromisoformat(args.until))
