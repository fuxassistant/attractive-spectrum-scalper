"""Stress the market-state prefix at time boundaries and replay the training admissions."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .legacy import HERE, REPO, RESULT, SCRATCH


# Boundary types are set by the calendar. Price outcomes play no role in choosing them.
CUTS = {
    "first_london_after_new_year": "2025-01-02 08:03",
    "us_spring_dst_first_overlap": "2025-03-10 13:33",
    "european_summer_first_london": "2025-03-31 07:03",
    "month_end_new_york_close": "2025-04-30 20:57",
    "us_fall_transition_london": "2025-10-27 08:03",
    "year_end_new_york": "2025-12-31 16:03",
    "both_winter_first_us_overlap": "2026-01-05 14:33",
    "friday_employment_data": "2026-06-05 12:33",
}


def load_modules():
    os.environ["NUMBA_CACHE_DIR"] = str(SCRATCH / "numba_cache")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(REPO / "src"))


def audit_weeks():
    from poi_strategy.cache import Dataset

    data = Dataset(SCRATCH / "shared/cache")
    run = SCRATCH / "seed31_oneway0.1"
    cfg = json.loads((run / "run_contract.json").read_text())["config"]
    checkpoints = json.loads((run / "checkpoints.json").read_text())
    rows = []
    for week, check in enumerate(checkpoints):
        folder = run / "weeks" / check["week"]
        cutoff = check["trained_before_ms"]
        ids = data.train_indices(cutoff)
        if week:
            old = data.time[ids] < cutoff - cfg["replay_history_weeks"] * 7 * 86400000
            sample = np.random.default_rng(cfg["seed"] + week).choice(
                ids[old], min(int(old.sum()), cfg["rehearsal_rows"]), replace=False)
            ids = np.unique(np.r_[ids[~old], sample])
            receipt = json.loads((folder / "training_receipt.json").read_text())
        else:
            receipt = json.loads((run / "initial_enriched_receipt.json").read_text())
        legal_route = np.abs(data.route_label[ids]) == 1
        use_route = legal_route & (data.route_known[ids] < cutoff)
        ordinary_max = int(data.label_known[ids].max())
        aux_max = int(data.route_known[ids][use_route].max())
        next_max = int(data.time[data.next_index[ids]].max())
        digest = hashlib.sha256((folder / "adaptive.pt").read_bytes()).hexdigest()
        log = pd.read_parquet(folder / "enriched_adaptive_decisions.parquet",
                              columns=["available_ms", "fill_ms", "mark_ms", "source_row"])
        idx = data.time.searchsorted(log.available_ms.to_numpy())
        assert receipt["cutoff_ms"] == cutoff and len(ids) == receipt["rows"]
        assert ordinary_max == receipt["max_label_known_ms"] and use_route.sum() == receipt["auxiliary_mature_rows"]
        assert digest == check["model_sha256"] and max(ordinary_max, aux_max, next_max) < cutoff
        assert np.array_equal(data.source_row[idx], log.source_row)
        assert np.array_equal(data.fill_time[idx], log.fill_ms) and np.array_equal(data.label_known[idx], log.mark_ms)
        assert log.available_ms.min() >= cutoff and (log.fill_ms >= log.available_ms).all()
        rows.append(dict(week=check["week"], cutoff_ms=cutoff, admitted=len(ids), cash_known_max_ms=ordinary_max,
                         bootstrap_state_max_ms=next_max, admitted_routes=int(use_route.sum()),
                         excluded_immature_routes=int((legal_route & ~use_route).sum()), route_known_max_ms=aux_max,
                         model_sha256=digest, decisions=len(log), same_clock_fills=int((log.available_ms==log.fill_ms).sum())))
    frame = pd.DataFrame(rows)
    assert len(frame) == 89 and frame.decisions.sum() == 120539
    frame.to_csv(RESULT / "weekly_causality.csv", index=False)


def read_features(folder, stamp):
    from poi_strategy.cache import BASE, line_features
    from poi_strategy.enrichment import build_poi_features

    f = pd.concat([pd.read_parquet(p) for p in sorted((folder / "lines").glob("*.parquet"))], ignore_index=True)
    core, core_names = line_features(f)
    poi, poi_names, _ = build_poi_features(f[BASE], folder)
    ids = np.flatnonzero((f.available_ms.to_numpy() <= stamp) & (f.available_ms.to_numpy() % 180000 == 0))
    return f.available_ms.to_numpy()[ids], np.column_stack([core[ids], poi[ids]]), core_names + poi_names


def audit_prefixes():
    from market_repr.build import Builder

    cache = SCRATCH / "shared/cache"
    whole_t = np.load(cache / "time.npy", mmap_mode="r")
    whole_x = np.load(cache / "X.npy", mmap_mode="r")
    names = json.loads((cache / "manifest.json").read_text())["feature_names"][:179]
    raw = pd.read_csv(HERE / "data/raw/ctrader/OHLC/xauusd_m1_full.csv",
                      usecols=["timestamp_ms", "open", "high", "low", "close", "tick_volume"])
    t = raw.timestamp_ms.to_numpy()
    records = []
    for seq, (event, date) in enumerate(CUTS.items()):
        stamp = pd.Timestamp(date, tz="UTC").value // 1000000
        left, cut, right = t.searchsorted([stamp - 45*86400000, stamp, stamp + 3*86400000])
        base_t = base_x = None
        variants = ["prefix", "extend"]
        if seq in (1, 3, 5, 7):
            variants.append("shock")
        for variant in variants:
            folder = SCRATCH / "boundaries" / event / variant
            if not (folder / "manifest.json").exists():
                folder.parent.mkdir(parents=True, exist_ok=True)
                crop = raw.iloc[left:cut if variant == "prefix" else right].copy()
                if variant == "shock":
                    future = crop.timestamp_ms >= stamp
                    crop.loc[future, ["open", "high", "low", "close"]] += 125.0
                src = folder.parent / (variant + ".csv")
                crop.to_csv(src, index=False)
                Builder(src, folder).run()
            tt, xx, fields = read_features(folder, stamp)
            assert fields == names
            if variant == "prefix":
                base_t, base_x = tt, xx
                k = whole_t.searchsorted(tt[-1])
                assert whole_t[k] == tt[-1]
                same = np.isclose(whole_x[k, :179], xx[-1], atol=3e-6, rtol=1e-6, equal_nan=True)
                records.append(dict(event=event, variant="limited_vs_full_at_cut", scheduled_utc=date,
                                    endpoint_ms=int(tt[-1]), rows=1, mismatch_rows=int(not same.all()),
                                    mismatch_fields=[n for n,ok in zip(names,same) if not ok]))
            else:
                assert np.array_equal(base_t, tt)
                same = np.isclose(base_x, xx, atol=3e-6, rtol=1e-6, equal_nan=True)
                records.append(dict(event=event, variant=variant, scheduled_utc=date, endpoint_ms=int(tt[-1]),
                                    rows=len(tt), mismatch_rows=int((~same.all(1)).sum()),
                                    mismatch_fields=[n for n,ok in zip(names,same.all(0)) if not ok]))
            (RESULT / "boundary_prefixes.json").write_text(json.dumps(records, indent=2))
        print(event, records[-1], flush=True)


if __name__ == "__main__":
    load_modules()
    audit_weeks()
    audit_prefixes()
