"""Independent scalar target and real-prefix audits of prepared input artifacts."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments.mechanical_lab.data import ROOT, digest
from .loss import STATES, encode_outcome
from .prepare import build_origins

NS = 1_000_000_000


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _oracle():
    path = ROOT / "tests/test_relative_episode_targets.py"
    spec = importlib.util.spec_from_file_location("independent_episode_target_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.scalar_reference


def _check_hash(path, expected):
    if digest(path) != expected:
        raise AssertionError("Source or artifact hash mismatch: " + str(path))


def _compact_window(q, start, end, max_gap_seconds=30):
    """Drop only redundant publications, retaining all changes and support gaps.

    Both sides of any geometry/support transition are kept. A 15-second
    heartbeat plus its preceding publication prevents otherwise quiet source
    intervals from becoming false >30-second gaps in the scalar oracle. The
    initial as-of and last observed publications are always retained.
    """
    w = q.iloc[start:end].reset_index(drop=True)
    if len(w) <= 2:
        return w
    t = w.available_ns.to_numpy(np.int64)
    price = w.bid_nano.to_numpy(np.int64) + w.ask_nano.to_numpy(np.int64)
    support = (w.valid.to_numpy(bool) & w.epoch.ge(0).to_numpy()
               & w.bid_nano.gt(0).to_numpy() & w.ask_nano.gt(w.bid_nano).to_numpy())
    epoch = w.epoch.to_numpy(np.int64)
    gap_ns = int(max_gap_seconds * NS)
    heartbeat_ns = max(1, gap_ns // 2)
    transition = ((price[1:] != price[:-1]) | (support[1:] != support[:-1])
                  | (epoch[1:] != epoch[:-1]) | (np.diff(t) > gap_ns)
                  | (t[1:] // heartbeat_ns != t[:-1] // heartbeat_ns))
    keep = np.zeros(len(w), bool)
    keep[[0, -1]] = True
    changes = np.flatnonzero(transition)
    keep[changes] = True
    keep[changes + 1] = True
    compact = w.loc[keep].reset_index(drop=True)
    # Independent support and extrema checks protect the reduction itself.
    ct = compact.available_ns.to_numpy(np.int64)
    cp = compact.bid_nano.to_numpy(np.int64) + compact.ask_nano.to_numpy(np.int64)
    cs = (compact.valid.to_numpy(bool) & compact.epoch.ge(0).to_numpy()
          & compact.bid_nano.gt(0).to_numpy() & compact.ask_nano.gt(compact.bid_nano).to_numpy())
    ce = compact.epoch.to_numpy(np.int64)
    assert (t[0], t[-1], price[0], price[-1], price.min(), price.max()) == (
        ct[0], ct[-1], cp[0], cp[-1], cp.min(), cp.max())
    assert bool(support.all()) == bool(cs.all())
    assert bool((epoch == epoch[0]).all()) == bool((ce == ce[0]).all())
    assert bool((np.diff(t) > gap_ns).any()) == bool((np.diff(ct) > gap_ns).any())
    return compact


def _compare_oracle(result, expected, state):
    identity = f"{state['origin_id']} H={result['horizon']}"
    assert bool(result["known"]) == expected["known"], identity + " known"
    if not expected["known"]:
        assert result["event"] == "UNKNOWN" and result["state_index"] == -1, identity
        assert np.isnan(result["depth"]) and np.isnan(result["extension"]), identity
        return
    for key in ("event", "event_ns"):
        assert result[key] == expected[key], identity + " " + key
    for key in ("depth", "extension", "terminal", "event_seconds"):
        assert np.isclose(result[key], expected[key], rtol=0, atol=1e-12), identity + " " + key


def verify(root, sample_origins_per_day=20):
    started = time.perf_counter()
    root = Path(root)
    manifest = _read(root / "manifest.json")
    config = _read(root / "config.json")
    inventory = _read(root / "inventory.json")
    assert manifest["status"] == "PREPARED_EXPLORATORY"
    assert manifest["days"] == len(manifest["receipts"]) == len(inventory["dates"])
    assert len(STATES) == 73
    for name, expected in manifest["artifacts"].items():
        _check_hash(root / name, expected)
    catalog = ROOT / "data/derived/full_mbo_v1"
    for name, path in (("manifest", catalog / "manifest.json"),
                       ("admission", catalog / "training_catalog.json"),
                       ("inventory", ROOT / config["inventory"])):
        _check_hash(path, manifest["catalog_hashes"][name])
        assert inventory["catalog_hashes"][name] == manifest["catalog_hashes"][name]
    origins = pd.read_parquet(root / "origins.parquet")
    targets = pd.read_parquet(root / "targets.parquet")
    assert origins.origin_id.is_unique
    assert not origins.duplicated(["episode_id", "phase"]).any()
    assert not targets.duplicated(["origin_id", "horizon"]).any()
    assert set(targets.origin_id) == set(origins.origin_id)
    assert set(targets.horizon) == set(config["horizons_seconds"])
    assert targets.groupby("origin_id").size().eq(len(config["horizons_seconds"])).all()
    for name in ("anchor_ns", "extreme_ns", "recognized_ns", "bar_context_ns", "mbo_available_ns", "mbo_window_end_ns"):
        assert origins[name].dtype.kind in "iu", name
        assert origins[name].le(origins.t_ns).all(), name + " future availability"
    assert origins.anchor_ns.le(origins.extreme_ns).all()
    assert origins.mbo_scope.eq("GLOBAL_ROUTE_ACTIVITY").all()
    assert origins.loc[origins.x_activity_known.eq(1), "mbo_status"].eq("KNOWN").all()
    larger_unknown = origins.x_context_large_known.eq(0)
    assert origins.loc[larger_unknown, ["x_context_alignment", "x_context_large_depth", "x_context_amplitude_ratio"]].isna().all().all()
    for row in targets.to_dict("records"):
        if row["known"]:
            assert row["state_index"] == encode_outcome(row["event"], row["time_bin"], row["depth_bin"], row["extension_bin"])
            assert (row["event"] == "NONE") == (row["depth_bin"] == 0 and row["extension_bin"] == 0)
        else:
            assert row["state_index"] == -1 and row["event"] == "UNKNOWN"
            assert all(np.isnan(row[key]) for key in ("depth", "extension", "terminal", "event_seconds"))
    released = targets.merge(origins[["origin_id", "t_ns"]], on="origin_id", validate="many_to_one")
    assert (released.release_ns == released.t_ns + released.horizon * NS).all()
    cross_horizon = []
    horizons = sorted(config["horizons_seconds"])
    for short, long in zip(horizons, horizons[1:]):
        paired = targets[targets.horizon.eq(short)].set_index("origin_id").join(
            targets[targets.horizon.eq(long)].set_index("origin_id"), lsuffix="_short", rsuffix="_long")
        both = paired[paired.known_short & paired.known_long]
        first = both[both.event_short.ne("NONE")]
        assert (both.depth_long + 1e-12 >= both.depth_short).all()
        assert (both.extension_long + 1e-12 >= both.extension_short).all()
        assert first.event_short.eq(first.event_long).all()
        assert first.event_ns_short.eq(first.event_ns_long).all()
        assert not ((~paired.known_short) & paired.known_long).any()
        cross_horizon.append(dict(short_horizon=short, long_horizon=long, jointly_known=len(both),
            preserved_first_events=len(first), scale_decreases=0, first_event_changes=0,
            short_unknown_long_known=0, short_known_long_unknown=int((paired.known_short & ~paired.known_long).sum())))

    oracle = _oracle()
    checked_sources = {}
    comparisons = 0
    sampled_unknown = 0
    native_rows_in_windows = 0
    scalar_rows_in_windows = 0
    per_day = []
    prefixes = []
    prefixes_wanted = {"2026-06-22", "2026-08-24"}
    for rec in manifest["receipts"]:
        date = rec["date"]
        day_root = root / "days" / date
        assert _read(day_root / "receipt.json") == rec
        _check_hash(root / "config.json", rec["config_sha256"])
        for name, expected in rec["implementation"].items():
            _check_hash(Path(__file__).parent / name, expected)
        for name, expected in rec["source_hashes"].items():
            if name not in checked_sources:
                _check_hash(Path(name), expected)
                checked_sources[name] = expected
            assert checked_sources[name] == expected
        for name, expected in rec["artifacts"].items():
            _check_hash(day_root / name, expected)
        source = Path(rec["source"])
        q = pd.read_parquet(source / "quotes.parquet")
        qt = q.available_ns.to_numpy(np.int64)
        assert np.all(np.diff(qt) >= 0)
        day = origins.loc[origins.date.eq(date)].sort_values(["t_ns", "origin_id"]).reset_index(drop=True)
        y = targets.loc[targets.date.eq(date)]
        assert len(day) == rec["origins"] and len(y) == rec["target_rows"]
        assert int(y.known.sum()) == rec["known_targets"]
        day_payload = pd.read_parquet(day_root / "origins.parquet").sort_values(["t_ns", "origin_id"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(day, day_payload)
        pd.testing.assert_frame_equal(y.reset_index(drop=True), pd.read_parquet(day_root / "targets.parquet"))
        assert day.t_ns.ge(rec["selection_ns"]).all()
        asof = np.searchsorted(qt, day.t_ns.to_numpy(np.int64), "right") - 1
        assert np.all(asof >= 0)
        quote_price = q.bid_nano.to_numpy(np.int64)[asof] + q.ask_nano.to_numpy(np.int64)[asof]
        assert np.array_equal(quote_price, day.price2.to_numpy(np.int64))
        assert q.valid.to_numpy(bool)[asof].all()
        assert np.array_equal(q.epoch.to_numpy(np.int64)[asof], day.epoch.to_numpy(np.int64))

        # Fixed time-spread selection; append any unknown example so support
        # failures cannot disappear from the independent audit sample.
        selected = set(np.linspace(0, len(day) - 1, min(sample_origins_per_day, len(day)), dtype=int))
        unknown_ids = set(y.loc[~y.known, "origin_id"])
        if unknown_ids:
            selected.add(int(np.flatnonzero(day.origin_id.isin(unknown_ids).to_numpy())[0]))
        indexed_targets = y.set_index(["origin_id", "horizon"])
        count = 0
        for index in sorted(selected):
            state = day.iloc[[index]].to_dict("records")[0]
            for horizon in config["horizons_seconds"]:
                result = indexed_targets.loc[(state["origin_id"], horizon)].to_dict()
                result["horizon"] = horizon
                begin = int(np.searchsorted(qt, state["t_ns"], "right") - 1)
                end = int(np.searchsorted(qt, state["t_ns"] + horizon * NS, "right"))
                compact = _compact_window(q, begin, end, config["max_quote_gap_seconds"])
                native_rows_in_windows += end - begin
                scalar_rows_in_windows += len(compact)
                expected = oracle(compact, state, horizon, int(rec["coverage_end_ns"]), config["max_quote_gap_seconds"])
                _compare_oracle(result, expected, state)
                comparisons += 1
                count += 1
                sampled_unknown += int(not expected["known"])
        if date in prefixes_wanted:
            cutoff = int(pd.Timestamp(date + "T12:00:00Z").value)
            b = pd.read_parquet(source / "bars.parquet")
            s = pd.read_parquet(source / "seconds.parquet")
            prior_paths = [Path(path) for path in rec["source_hashes"]
                           if Path(path).name == "bars.parquet" and Path(path).parent != source]
            assert len(prior_paths) <= 1
            prior = pd.read_parquet(prior_paths[0]) if prior_paths else None
            if prior is not None:
                assert prior.available_ns.max() < cutoff
            rebuilt, _ = build_origins(q[q.available_ns <= cutoff], b[b.available_ns <= cutoff],
                                       s[s.available_ns <= cutoff], config, rec["selection_ns"],
                                       date, rec["symbol"], prior,
                                       coverage_end_ns=min(int(rec["coverage_end_ns"]), cutoff + 1))
            expected_prefix = day[day.t_ns <= cutoff].sort_values("origin_id").reset_index(drop=True)
            rebuilt = rebuilt.sort_values("origin_id").reset_index(drop=True)
            pd.testing.assert_frame_equal(rebuilt[expected_prefix.columns], expected_prefix,
                                          check_exact=True)
            prefixes.append(dict(date=date, cutoff_ns=cutoff, rows=len(rebuilt),
                                 previous_bars_loaded=bool(prior_paths), comparison="ALL_COLUMNS_EXACT"))
        per_day.append(dict(date=date, origins=len(day), target_rows=len(y),
                            unknown_targets=int((~y.known).sum()), scalar_comparisons=count))
        print(json.dumps(dict(date=date, scalar_comparisons=count,
                              cumulative_comparisons=comparisons)), flush=True)
    assert {p["date"] for p in prefixes} == prefixes_wanted
    report = dict(
        status="PASS", prepared_manifest_sha256=digest(root / "manifest.json"),
        verifier_sha256=digest(Path(__file__)), scalar_oracle_sha256=digest(ROOT / "tests/test_relative_episode_targets.py"),
        days=len(per_day), origins=len(origins), target_rows=len(targets),
        source_files_hashed=len(checked_sources), independent_scalar_comparisons=comparisons,
        sampled_unknown_targets=sampled_unknown, unknown_targets=int((~targets.known).sum()),
        first_event_counts=targets.event.value_counts().to_dict(),
        mbo_status_counts=origins.mbo_status.value_counts().to_dict(),
        native_rows_in_sample_windows=native_rows_in_windows, scalar_rows_after_exact_reduction=scalar_rows_in_windows,
        reduction="Preserve every price/support/epoch change, both gap boundaries, 15s heartbeats, first/last publications",
        finite_outcome_states=len(STATES), all_origin_native_price_and_clock_checks=True,
        cross_horizon_coherence=cross_horizon, larger_context_unknown_rows=int(larger_unknown.sum()),
        larger_context_unknown_values_masked=True,
        one_origin_per_episode_phase=True, prefix_rebuilds=prefixes, per_day=per_day,
        elapsed_seconds=time.perf_counter() - started,
        limitations=["Exploratory reused days; no forecast or executable-profit validation implied",
                     "Scalar oracle checks a deterministic time-spread subset plus unknown examples",
                     "MBO feature values reuse the tested builder; publication/support metadata checked here"],
    )
    (root / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="research_results/relative_episode_v1/input_v3")
    parser.add_argument("--origins-per-day", type=int, default=20)
    args = parser.parse_args()
    if args.origins_per_day < 20:
        parser.error("At least 20 sampled origins per day are required")
    report = verify(ROOT / args.input, args.origins_per_day)
    print(json.dumps({key: report[key] for key in (
        "status", "days", "origins", "target_rows", "source_files_hashed",
        "independent_scalar_comparisons", "unknown_targets", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    main()
