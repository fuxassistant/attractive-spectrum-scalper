"""Build causal origins and separate hindsight plan outcomes, grouped by source date."""
import argparse
import hashlib
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import episodes, kernel

HERE = Path(__file__).resolve().parent


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_dates(cfg):
    groups = {}
    for date in episodes.development_days():
        if cfg["start_date"] <= date < cfg["end_date_exclusive"]:
            key = (pd.Timestamp(date).strftime("%G-W%V"), date >= cfg["validation_start"])
            groups.setdefault(key, []).append(date)
    def order(date):
        return hashlib.sha256(("amp-v1:" + date).encode()).hexdigest()
    return sorted(min(days, key=order) for days in groups.values())


def menu(cfg):
    rows = []
    for side, zone, entry, target, stop, horizon, guard in product(
        cfg["sides"], cfg["zone_fractions"], cfg["entry_modes"], cfg["target_fractions"],
        cfg["stop_fractions"], cfg["horizons_s"], cfg["stop_modes"],
    ):
        mode, grace, extra = guard
        rows.append((len(rows), side, zone, entry, target, stop, horizon, mode, grace, extra))
    return pd.DataFrame(rows, columns=["plan_id", "side", "zone_fraction", "entry_mode",
                                       "target_fraction", "stop_fraction", "horizon_s",
                                       "stop_mode", "grace_s", "extra_adverse"])


def clock_slots(frame):
    utc = pd.to_datetime(frame["decision_ns"], utc=True)
    # Scheduled wall-clock slots only. Publication/auction/holiday status is unknown.
    for zone, names in {
        "Asia/Shanghai": {"sge_open":540, "sge_am":615, "sge_pm":855},
        "Europe/London": {"london_open":480, "lbma_am":630, "lbma_pm":900, "fx_1600":960},
        "America/New_York": {"comex_0820":500, "us_0830":510, "us_cash":570,
                             "us_1000":600, "gc_settle_start":809}
    }.items():
        clock = utc.dt.tz_convert(zone)
        minute = clock.dt.hour * 60 + clock.dt.minute
        for name, anchor in names.items():
            frame["minutes_from_slot_" + name] = (minute - anchor).astype("int16")


def make_day(day, cfg, plans, first_id):
    origins = episodes.make_origins(day, scales_s=tuple(cfg["scales_s"]), stride_s=cfg["stride_s"],
                                   start_utc=cfg["start_utc"], end_utc=cfg["end_utc"]).copy()
    origins["origin_id"] = np.arange(first_id, first_id + len(origins), dtype="int64")
    origins["split"] = "train" if day.date < cfg["validation_start"] else "validation"
    origins["lookback_s"] = origins["scale_s"]
    origins["position"] = origins["position_frac"]
    origins["width"] = origins["upper"] - origins["lower"]
    origins["source_eligible"] = origins["eligible"]
    origins["eligible"] &= origins.width >= cfg["minimum_width"]
    origins.loc[origins.source_eligible & ~origins.eligible, "admission_reason"] = "BELOW_MIN_WIDTH"
    clock_slots(origins)
    selected = origins.loc[origins.eligible]
    changes = np.flatnonzero(np.diff(day.segment) != 0) + 1
    segments = {day.segment[a]:slice(a,b) for a,b in zip(np.r_[0,changes], np.r_[changes,len(day.segment)])
                if day.segment[a] >= 0}
    side = plans.side.to_numpy()
    z = plans.zone_fraction.to_numpy()
    target = plans.target_fraction.to_numpy()
    stop = plans.stop_fraction.to_numpy()
    horizons = plans.horizon_s.to_numpy()
    returning = plans.entry_mode.to_numpy() == "return"
    grace = plans.grace_s.to_numpy()
    extra = plans.extra_adverse.to_numpy()
    result = []
    levels = []
    tick = cfg["tick"]
    def snap(value):
        return np.round(np.rint(value / tick) * tick, 8)
    for o in selected.itertuples(index=False):
        edge = np.where(side == 1, o.lower, o.upper)
        entry = snap(edge + side * o.width * z)
        confirm = np.where(returning, max(tick, snap(cfg["return_fraction"] * o.width)), 0.)
        target_px = snap(edge + side * o.width * target)
        stop_px = snap(edge - side * o.width * stop)
        # A protective stop is at least one tick beyond the edge after tick rounding.
        stop_px = np.where(side == 1, np.minimum(stop_px, snap(edge)-tick),
                           np.maximum(stop_px, snap(edge)+tick)).round(8)
        params = np.column_stack((side, entry, confirm, target_px, stop_px, horizons, grace, extra))
        sl = segments[o.segment]
        raw = kernel.run_plans(day.t_ns[sl], day.bid[sl], day.ask[sl], int(o.decision_ns), params,
                               cfg["entry_ttl_s"], cfg["latency_ms"], cfg["fee"], cfg["max_gap_s"])
        result.append(raw)
        levels.append(np.column_stack((entry, confirm, target_px, stop_px)))
    if not result:
        return origins, None
    outcome = pd.DataFrame(np.concatenate(result), columns=kernel.RESULT_COLUMNS)
    for col in ("status","reason","entry_offset_ns","exit_offset_ns"):
        outcome[col] = outcome[col].fillna(-1).astype("int64")
    outcome[["entry_level","confirm_distance","target_level","stop_level"]] = np.concatenate(levels)
    for col in plans:
        outcome[col] = np.tile(plans[col].to_numpy(), len(selected))
    outcome["origin_id"] = np.repeat(selected.origin_id.to_numpy(),len(plans))
    outcome["date"] = day.date
    outcome["risk_unit"] = np.repeat(np.maximum(cfg["risk_floor"], selected.width.to_numpy()
                                                * cfg["width_risk_fraction"]),len(plans))
    for label in ("strict","favorable"):
        rule = cfg[label]
        risk = outcome.risk_unit.round(8)
        net = outcome.net.round(8)
        gain = (net >= (rule["min_net_R"] * risk).round(8)) if label == "strict" else (
            net > (rule["min_net_exclusive_R"] * risk).round(8))
        ok = (outcome.status.eq(1) & gain & (outcome.mae.round(8) <= (rule["max_mae_R"]*risk).round(8))
              & (outcome.giveback.round(8) <= (rule["max_giveback_R"]*risk).round(8)))
        outcome[label+"_ok"] = ok.astype("boolean").mask(outcome.status.eq(2))
    return origins, outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="First preselected date only")
    args = parser.parse_args()
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    dates = select_dates(cfg)
    if args.pilot:
        dates = dates[:1]
    if not dates:
        raise ValueError("No development dates")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "config.json", cfg)
    plans = menu(cfg)
    plans.to_parquet(out / "plans.parquet", index=False)
    receipt = {"dates":dates, "source_code":{name:sha256(HERE/name) for name in
               ("config.json","episodes.py","kernel.py","run.py")}, "days":[], "status":"BUILDING"}
    dump(out / "receipt.json", receipt)
    origin_frames = []
    writer = None
    offset = 0
    try:
        for date in dates:
            started = time.perf_counter()
            day = episodes.load_native(date, max_gap_s=cfg["max_gap_s"])
            origins, outcomes = make_day(day,cfg,plans,offset)
            offset += len(origins)
            origin_frames.append(origins)
            if outcomes is not None:
                table = pa.Table.from_pandas(outcomes, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(out / "outcomes.partial.parquet", table.schema, compression="zstd")
                writer.write_table(table)
            rec = {"date":date,"symbol":day.symbol,"source":str(day.source),"source_sha256":day.source_sha256,
                   "origins":len(origins),"eligible":int(origins.eligible.sum()),
                   "outcomes":len(outcomes) if outcomes is not None else 0,"seconds":round(time.perf_counter()-started,2)}
            receipt["days"].append(rec)
            print(date,rec["eligible"],rec["outcomes"],rec["seconds"],flush=True)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise RuntimeError("No supported origins")
    pd.concat(origin_frames, ignore_index=True).to_parquet(out / "origins.parquet",index=False)
    (out/"outcomes.partial.parquet").rename(out/"outcomes.parquet")
    receipt["sha256"] = {name:sha256(out/name) for name in ("origins.parquet","outcomes.parquet","plans.parquet")}
    receipt["status"] = "OUTCOMES_BUILT"
    dump(out / "receipt.json",receipt)


if __name__ == "__main__":
    main()
