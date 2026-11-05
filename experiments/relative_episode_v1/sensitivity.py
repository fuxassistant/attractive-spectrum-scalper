"""Bounded organizer sensitivity on four predeclared dates; no model selection.

Only the organizer counter threshold and reversal scales vary. Target geometry,
first-event definition, full-horizon scale bins and the 300-second horizon remain
fixed. These are descriptive counts on previously inspected dates, not measures
of forecast quality or independent evidence of a tradable advantage.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments.mechanical_lab.data import ROOT, digest
from experiments.loser_walkforward_v2.prepare import check, dump
from .prepare import build_origins, validate_config
from .targets import quote_arrays, target_from_arrays


DATES = ("2026-06-22", "2026-07-13", "2026-08-03", "2026-08-24")
HORIZON = 300
QUANTILES = (0.1, 0.5, 0.9)


def configurations(base: dict) -> list[tuple[str, dict]]:
    result = [("base", deepcopy(base))]
    for fraction in (0.10, 0.25):
        config = deepcopy(base)
        config["counter_fraction"] = fraction
        result.append((f"counter_{fraction:.2f}", config))
    for name, local, broad in (("scales_smaller", 0.6, 1.2), ("scales_larger", 1.0, 2.0)):
        config = deepcopy(base)
        config["scales"] = {"local": local, "broad": broad}
        result.append((name, config))
    for _, config in result:
        validate_config(config)
    return result


def _quantiles(series: pd.Series) -> dict:
    return {f"q{int(q * 100)}": float(series.quantile(q)) if len(series) else None for q in QUANTILES}


def aggregate(frame: pd.DataFrame, keys: tuple[str, ...]) -> list[dict]:
    records = []
    for values, group in frame.groupby(list(keys), sort=False, dropna=False):
        values = values if isinstance(values, tuple) else (values,)
        known = group.loc[group.known]
        events = known.loc[known.event.ne("NONE")]
        event_fractions = {event: float(known.event.eq(event).mean()) if len(known) else None
                           for event in ("NONE", "DEEP", "EXTEND")}
        records.append({
            **dict(zip(keys, values)), "origins": len(group),
            "unique_episodes": int(group.episode_id.nunique()), "known": len(known),
            "unknown": len(group) - len(known), "known_fraction": len(known) / len(group),
            "first_event_fractions_among_known": event_fractions,
            "depth_quantiles": _quantiles(known.depth),
            "extension_quantiles": _quantiles(known.extension),
            "median_first_event_seconds": float(events.event_seconds.median()) if len(events) else None,
            "min_amplitude": float(group.amplitude.min()),
            "median_amplitude": float(group.amplitude.median()),
        })
    return records


def intersection(base: pd.DataFrame, other: pd.DataFrame, variant: str, date: str) -> dict:
    columns = ["t_ns", "phase", "scale"]
    if base.duplicated(columns).any() or other.duplicated(columns).any():
        raise AssertionError("Clock/phase/scale comparison key is not unique")
    geom = ["side", "anchor2", "extreme2"]
    a = base.set_index(columns)[geom]
    b = other.set_index(columns)[geom]
    common = a.index.intersection(b.index)
    same_geometry = (a.loc[common].to_numpy() == b.loc[common].to_numpy()).all(axis=1)
    n, nb, nv = len(common), len(a), len(b)
    return {
        "variant": variant, "date": date, "base_origins": nb, "variant_origins": nv,
        "intersection": n, "intersection_over_base": n / nb if nb else None,
        "intersection_over_variant": n / nv if nv else None,
        "jaccard": n / (nb + nv - n) if nb + nv - n else None,
        "same_side_anchor_extreme_on_intersection": int(same_geometry.sum()),
        "same_geometry_fraction_on_intersection": float(same_geometry.mean()) if n else None,
    }


def validate_base(input_dir: Path, date: str, origins: pd.DataFrame, targets: pd.DataFrame) -> dict:
    old_origins = pd.read_parquet(input_dir / "days" / date / "origins.parquet")
    old_targets = pd.read_parquet(input_dir / "days" / date / "targets.parquet")
    old_targets = old_targets.loc[old_targets.horizon.eq(HORIZON)]
    origin_cols = ["t_ns", "anchor2", "extreme2", "price2", "side", "phase", "scale", "amplitude"]
    target_cols = ["known", "event", "event_ns", "depth", "extension", "terminal", "event_seconds",
                   "native_updates", "horizon", "release_ns", "state_index", "depth_bin", "extension_bin", "time_bin"]
    for fresh, previous, columns in ((origins, old_origins, origin_cols), (targets, old_targets, target_cols)):
        a = fresh.set_index("origin_id")[columns].sort_index()
        b = previous.set_index("origin_id")[columns].sort_index()
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    return {"date": date, "origin_rows_exact": len(origins), "target_rows_exact": len(targets),
            "comparison": "Origin identity/geometry and all native target fields exactly equal input_v3 day artifacts."}


def run(input_dir: Path, out_dir: Path) -> Path:
    started = time.perf_counter()
    input_dir = input_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = input_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config_path = input_dir / "config.json"
    base_config = json.loads(config_path.read_text(encoding="utf-8"))
    variants = configurations(base_config)
    receipts = {r["date"]: r for r in manifest["receipts"]}
    missing = set(DATES) - receipts.keys()
    if missing:
        raise ValueError(f"Predeclared sensitivity dates missing: {sorted(missing)}")
    all_frames, overlap, source_receipts, base_checks = [], [], [], []
    for date in DATES:
        day_started = time.perf_counter()
        receipt = receipts[date]
        market = Path(receipt["source"])
        # Verify every original source receipt before loading each source once.
        for filename, expected in receipt["source_hashes"].items():
            check(Path(filename), expected)
        market_manifest = json.loads((market / "manifest.json").read_text(encoding="utf-8"))
        coverage = int(market_manifest["input"]["end_ns"]) + 1
        if coverage != int(receipt["coverage_end_ns"]):
            raise AssertionError("Receipt coverage differs from original market manifest")
        q = pd.read_parquet(market / "quotes.parquet")
        bars = pd.read_parquet(market / "bars.parquet")
        seconds = pd.read_parquet(market / "seconds.parquet")
        previous_paths = [Path(p) for p in receipt["source_hashes"]
                          if Path(p).name == "bars.parquet" and Path(p).parent != market]
        if len(previous_paths) > 1:
            raise ValueError("Ambiguous previous-day source")
        previous_bars = pd.read_parquet(previous_paths[0]) if previous_paths else None
        arrays = quote_arrays(q)
        base_origins = None
        for name, config in variants:
            origins, _ = build_origins(q, bars, seconds, config, int(receipt["selection_ns"]), date,
                                       receipt["symbol"], previous_bars, coverage_end_ns=coverage)
            if origins.empty:
                raise ValueError(f"No origins for fixed date/variant: {date}/{name}")
            targets = pd.DataFrame([
                {"origin_id": row["origin_id"],
                 **target_from_arrays(arrays, row, HORIZON, coverage, config["max_quote_gap_seconds"])}
                for row in origins.to_dict("records")
            ])
            if name == "base":
                base_origins = origins
                base_checks.append(validate_base(input_dir, date, origins, targets))
            overlap.append(intersection(base_origins, origins, name, date))
            columns = ["origin_id", "episode_id", "date", "scale", "phase", "t_ns", "amplitude"]
            combined = origins[columns].merge(targets, on="origin_id", validate="one_to_one")
            combined["variant"] = name
            all_frames.append(combined)
        source_receipts.append({"date": date, "symbol": receipt["symbol"], "quote_rows": len(q),
                                "source_hashes": receipt["source_hashes"],
                                "coverage_end_ns": coverage,
                                "previous_bars": str(previous_paths[0]) if previous_paths else None,
                                "elapsed_seconds": time.perf_counter() - day_started})
        print(json.dumps({"date": date, "variants": len(variants), "base_origins": len(base_origins),
                          "elapsed_seconds": time.perf_counter() - day_started}), flush=True)
    frame = pd.concat(all_frames, ignore_index=True)
    here = Path(__file__).resolve().parent
    result = {
        "status": "DESCRIPTIVE_ORGANIZER_SENSITIVITY_COMPLETE",
        "scope": "Four predeclared previously inspected dates; five fixed organizer settings; H300 only. "
                 "No model retraining, performance ranking, best-setting selection, trading policy or equity evaluation.",
        "dates": list(DATES), "horizon_seconds": HORIZON,
        "configs": {name: config for name, config in variants},
        "fixed_target": {"transition_fraction": .25, "scale_bin_edges": [.25, .75, 1.5],
                         "time_bin_fractions": [.2, .6, 1.],
                         "scale_scope": "D from current price and U beyond frozen extreme over full H; first event separately."},
        "definitions": {
            "event_fraction_denominator": "Known targets only; unknown is never NONE.",
            "quantiles": "Pooled origins, q10/q50/q90 on known full-horizon D/U; descriptive, no uncertainty claim.",
            "median_first_event_seconds": "Only known DEEP or EXTEND events; NONE excluded.",
            "intersection_key": "Exact (t_ns, phase, scale) within the same date. Episode numbering may change.",
            "intersection_interpretation": "Same key does not guarantee the same anchor/extreme/side. Their agreement is reported separately.",
            "sampling_dependence": "DRIVE/COUNTER observations may share an episode; origins and horizons overlap. Counts are not independent trials.",
        },
        "by_variant_date_scale_phase": aggregate(frame, ("variant", "date", "scale", "phase")),
        "by_variant_scale_phase": aggregate(frame, ("variant", "scale", "phase")),
        "by_variant": aggregate(frame, ("variant",)),
        "origin_intersection_vs_base": overlap,
        "base_reproduction_checks": base_checks,
        "source_receipts": source_receipts,
        "input_manifest_sha256": digest(manifest_path), "input_config_sha256": digest(config_path),
        "implementation": {name: digest(here / name) for name in
                           ("sensitivity.py", "organizer.py", "prepare.py", "targets.py", "loss.py", "schedule.py")},
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = out_dir / "sensitivity.json"
    dump(output, result)
    print(json.dumps({"output": str(output), "origins_all_settings": len(frame),
                      "elapsed_seconds": result["elapsed_seconds"]}), flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(ROOT / args.input, ROOT / args.out)


if __name__ == "__main__":
    main()
