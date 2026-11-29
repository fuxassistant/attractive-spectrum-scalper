"""Compare a user-configured one-way stop to the original stop on identical recorded GC entries."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import dynamic_engine as engine
from . import dynamic_study
from .build import sha256, write_json


def rule_table(args):
    numeric = [args.activation_r, args.distance, args.target_w, args.fee]
    if args.floor_r is not None:
        numeric.append(args.floor_r)
    if not np.isfinite(numeric).all():
        raise ValueError("Rule parameters must be finite")
    if args.target_w <= 0 or args.distance <= 0 or min(args.activation_r, args.fee, args.exit_latency_ms) < 0:
        raise ValueError("Target and distance must be positive; activation, fee and latency must be nonnegative")
    if args.floor_r is not None and args.floor_r < 0:
        raise ValueError("Use a nonnegative locked profit or omit --floor-r")
    if not 1 <= args.cadence_s <= 540 or not 1 <= args.window_s <= 540:
        raise ValueError("Cadence and lookback must be 1..540 seconds")
    if args.family == "fraction_locked" and args.distance > 1:
        raise ValueError("A locked fraction must be in (0,1]")
    chosen = [engine.TYPES.index(args.family), args.activation_r, args.distance, args.cadence_s,
              args.window_s, -1 if args.floor_r is None else args.floor_r]
    return pd.DataFrame([[0, 0, 0, 5, 10, -1], chosen], columns=engine.FIELDS)


def date_ledger(args, paths, date, rules):
    paths_hash = json.loads((paths / "complete.json").read_text())[date]
    for extension, expected in paths_hash.items():
        if sha256(paths / (date + extension)) != expected:
            raise ValueError(f"Packed native paths changed on {date}")
    proposals, fills, values = dynamic_study.replay(
        paths, date, rules, [args.target_w], args.exit_latency_ms, args.fee,
    )
    origin_file = args.root / "development_v1" / "days" / date / "origins.parquet"
    origins = pd.read_parquet(origin_file, columns=["origin_id", "eligible"])
    entries = proposals.loc[proposals.entry_mode.eq(args.entry), [
        "origin_id", "entry_id", "entry_status", "entry_price", "side", "risk_unit",
    ]]
    ledger = origins.merge(entries, on="origin_id", how="left", validate="one_to_one")
    if not np.array_equal(ledger.eligible, ledger.entry_id.notna()):
        raise ValueError("Scheduled geometry and available entry paths disagree")
    ledger["date"] = date
    flat = ledger.entry_status.isna() | ledger.entry_status.isin([0, 3])
    for j, role in enumerate(["hard", "custom"]):
        outcomes = pd.DataFrame(values[:, 0, j], columns=[f"{role}_{c}" for c in engine.RESULT])
        outcomes["entry_id"] = fills.entry_id.to_numpy()
        ledger = ledger.merge(outcomes, on="entry_id", how="left", validate="many_to_one")
        ledger.loc[flat, f"{role}_known"] = 1
        ledger.loc[flat, [f"{role}_{s}" for s in ["net", "mae", "giveback", "amendments"]]] = 0
        ledger[f"{role}_known"] = ledger[f"{role}_known"].fillna(0).astype(bool)
    if not ledger.origin_id.is_unique:
        raise ValueError("An account slot was counted twice")
    return ledger, sha256(origin_file)


def summarize(rows):
    both = rows.hard_known & rows.custom_known
    closed = rows.entry_status.eq(1)
    paired = rows[both & closed]
    return dict(scheduled=len(rows), submitted=int(rows.eligible.sum()), filled=int(closed.sum()),
                hard_unknown=int((~rows.hard_known).sum()), custom_unknown=int((~rows.custom_known).sum()),
                paired_closures=len(paired), amended_positions=int(rows.custom_amendments.gt(0).sum()),
                hard_net_known=float(rows.hard_net.sum()), custom_net_known=float(rows.custom_net.sum()),
                paired_cash_delta=float((paired.custom_net - paired.hard_net).sum()),
                paired_giveback_saved=float((paired.hard_giveback - paired.custom_giveback).sum()),
                winner_dollars_clipped=float((paired.hard_net - paired.custom_net).clip(lower=0)[paired.hard_net.gt(0)].sum()))


def run(args):
    rules = rule_table(args)
    paths = args.root / "dynamic_paths_v1"
    dates = sorted(d for d in json.loads((paths / "complete.json").read_text()) if args.start <= d <= args.end)
    if not dates:
        raise ValueError("No recorded source dates in the requested interval")
    if args.out.exists():
        raise FileExistsError(args.out)
    ledgers, origin_hash = [], {}
    for date in dates:
        frame, origin_hash[date] = date_ledger(args, paths, date, rules)
        ledgers.append(frame)
    all_rows = pd.concat(ledgers, ignore_index=True)
    daily = [dict(date=date, **summarize(part)) for date, part in all_rows.groupby("date")]
    result = summarize(all_rows)
    args.out.mkdir(parents=True, exist_ok=False)
    all_rows.to_parquet(args.out / "ledger.parquet", index=False)
    pd.DataFrame(daily).to_csv(args.out / "by_day.csv", index=False)
    write_json(args.out / "receipt.json", dict(
        configuration={k: v for k, v in vars(args).items() if k not in {"root", "out"}},
        dates=dates, summary=result, source=sha256(Path(__file__)), engine=sha256(Path(engine.__file__)),
        replay=sha256(Path(dynamic_study.__file__)), packed_market=sha256(paths / "complete.json"),
        origin_files=origin_hash, ledger=sha256(args.out / "ledger.parquet"), daily=sha256(args.out / "by_day.csv"),
        units="USD per troy ounce; one non-overlapping scheduled account, original 100ms entry latency. "
              "The selected latency affects amendments and exits only. Unknown sums are excluded.",
    ))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", required=True, help="First recorded date, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Last recorded date, YYYY-MM-DD")
    parser.add_argument("--entry", choices=["touch", "return"], default="return")
    parser.add_argument("--family", choices=engine.TYPES, default="peak_width")
    parser.add_argument("--activation-r", type=float, default=.5)
    parser.add_argument("--distance", type=float, default=.35, help="R units, locked fraction, or volatility multiplier, according to family")
    parser.add_argument("--cadence-s", type=int, default=2)
    parser.add_argument("--window-s", type=int, default=15)
    parser.add_argument("--floor-r", type=float, help="Minimum net profit to lock in R. Omit to disable.")
    parser.add_argument("--target-w", type=float, default=.5, help="Target distance from the entry wall, in corridor widths")
    parser.add_argument("--fee", type=float, default=.30, help="Round-trip cost in USD/oz in addition to the observed spread")
    parser.add_argument("--exit-latency-ms", type=int, default=100)
    run(parser.parse_args())
