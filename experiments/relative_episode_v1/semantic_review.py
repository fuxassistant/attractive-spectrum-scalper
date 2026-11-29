"""Reproducible descriptive semantic audit of frozen episode-relative targets.

This module does not train, select a policy, change labels, or inspect model
scores. Gallery candidates depend only on named prefix predicates and a fixed
hash. Outcome-conditioned tables describe omissions in the target vocabulary;
they are not a procedure for selecting the visual gallery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .loss import STATES


ROOT = Path(__file__).resolve().parents[2]
SELECTION_PREFIX = "semantic-prefix-v1:"


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _percent(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else None


def _distribution(series):
    counts = series.value_counts().sort_index()
    return [dict(value=value, count=int(count), percent=_percent(count, len(series)))
            for value, count in counts.items()]


def _quantiles(series, levels=(.1, .5, .9, .99)):
    return {str(q): float(series.quantile(q)) for q in levels}


def _prefix_scenes(origins):
    # No target frame or model prediction is supplied to this function.
    criteria = {
        "local_drive_aligned": origins.scale.eq("local") & origins.phase.eq("DRIVE")
            & origins.x_context_large_known.eq(1) & origins.x_context_alignment.eq(1),
        "local_counter_opposed": origins.scale.eq("local") & origins.phase.eq("COUNTER")
            & origins.x_context_large_known.eq(1) & origins.x_context_alignment.eq(-1),
        "broad_counter_aligned": origins.scale.eq("broad") & origins.phase.eq("COUNTER")
            & origins.x_context_large_known.eq(1) & origins.x_context_alignment.eq(1),
    }
    fields = ["origin_id", "date", "scale", "phase", "side", "t_ns",
              "origin_price", "anchor_price", "extreme_price", "amplitude", "known_depth",
              "leg_seconds", "age_since_recognition", "efficiency", "x_context_alignment",
              "x_context_large_depth", "x_activity_known"]
    selected = []
    for name, mask in criteria.items():
        candidates = origins.loc[mask].copy()
        if candidates.empty:
            selected.append(dict(predicate=name, eligible_prefixes=0, origin_id=None))
            continue
        candidates["selection_hash"] = candidates.origin_id.map(
            lambda ident: hashlib.sha256((SELECTION_PREFIX + ident).encode()).hexdigest())
        row = candidates.sort_values(["selection_hash", "origin_id"]).iloc[0]
        selected.append(dict(
            predicate=name, eligible_prefixes=len(candidates),
            selection_hash=row.selection_hash, selection_rule="MIN_SHA256_PREFIX_ONLY",
            time_utc=pd.Timestamp(int(row.t_ns), tz="UTC").isoformat(),
            **{field: row[field] for field in fields},
        ))
    return selected


def review(input_path):
    source = Path(input_path)
    config = json.loads((source / "config.json").read_text())
    manifest = json.loads((source / "manifest.json").read_text())
    origins = pd.read_parquet(source / "origins.parquet")
    targets = pd.read_parquet(source / "targets.parquet")
    if origins.origin_id.duplicated().any() or targets.duplicated(["origin_id", "horizon"]).any():
        raise ValueError("Origin or origin/horizon identity is duplicated")
    main_origins = origins.loc[~origins.date.isin(config["excluded_main_dates"])].copy()
    # Select gallery prefixes before making the target join.
    scenes = _prefix_scenes(main_origins)
    frame = main_origins.merge(targets.drop(columns=["date", "episode_id"]),
                               on="origin_id", validate="one_to_many")
    phase_geometry = []
    for (scale, phase), group in main_origins.groupby(["scale", "phase"]):
        phase_geometry.append(dict(
            scale=scale, phase=phase, origins=len(group), unique_episodes=group.episode_id.nunique(),
            amplitude_usd_per_oz=_quantiles(group.amplitude),
            already_observed_depth_fraction=_quantiles(group.known_depth),
            leg_seconds=_quantiles(group.leg_seconds),
            recognition_age_seconds=_quantiles(group.age_since_recognition),
            native_path_efficiency=_quantiles(group.efficiency),
            larger_context_known_percent=100 * group.x_context_large_known.mean(),
            extension_to_deep_distance_ratio=_quantiles(1 + 4 * group.known_depth),
        ))
    horizons = []
    for horizon, all_rows in frame.groupby("horizon"):
        known = all_rows.loc[all_rows.known]
        if known.empty:
            raise ValueError(f"No supported targets at horizon {horizon}")
        event_rows = known.loc[known.event.ne("NONE")]
        depth_hit = known.depth.ge(.25)
        extension_hit = known.extension.ge(.25)
        both = depth_hit & extension_hit
        extension_return = extension_hit & known.terminal.le(0)
        depth_recover = depth_hit & known.terminal.ge(0)
        phase_targets = []
        for (scale, phase), group in known.groupby(["scale", "phase"]):
            phase_targets.append(dict(
                scale=scale, phase=phase, supported_targets=len(group),
                events=_distribution(group.event),
                depth_top_bin_count=int(group.depth_bin.eq(3).sum()),
                depth_top_bin_percent=100 * group.depth_bin.eq(3).mean(),
                extension_top_bin_count=int(group.extension_bin.eq(3).sum()),
                extension_top_bin_percent=100 * group.extension_bin.eq(3).mean(),
            ))
        label_groups = known.groupby("state_index").agg(
            count=("origin_id", "size"),
            terminal_q10=("terminal", lambda v: v.quantile(.1)),
            terminal_q90=("terminal", lambda v: v.quantile(.9)),
            negative_fraction=("terminal", lambda v: (v < 0).mean()),
            positive_fraction=("terminal", lambda v: (v > 0).mean()),
        )
        mixed = label_groups.loc[(label_groups.negative_fraction > .1)
                                & (label_groups.positive_fraction > .1)
                                & (label_groups["count"] >= 50)].sort_values("count", ascending=False)
        examples = []
        for state_index, row in mixed.head(2).iterrows():
            examples.append(dict(state_index=int(state_index), state=list(STATES[int(state_index)]),
                                 **row.to_dict()))
        tails = {}
        for name in ("depth", "extension"):
            tail = known.loc[known[name].ge(1.5), name]
            tails[name] = dict(top_bin_start=1.5, count=len(tail),
                               percent_of_supported=_percent(len(tail), len(known)),
                               quantiles_within_top_bin=_quantiles(tail),
                               count_ge_3=int(known[name].ge(3).sum()),
                               percent_ge_3=100 * known[name].ge(3).mean(),
                               maximum=float(known[name].max()))
        horizons.append(dict(
            horizon_seconds=int(horizon), target_rows=len(all_rows), supported_targets=len(known),
            unknown_targets=int((~all_rows.known).sum()),
            unknown_origin_ids=all_rows.loc[~all_rows.known, "origin_id"].to_list(),
            observed_catalog_states=known.state_index.nunique(), events=_distribution(known.event),
            depth_bins=_distribution(known.depth_bin), extension_bins=_distribution(known.extension_bin),
            first_event_timing=dict(event_targets=len(event_rows),
                                    event_seconds_quantiles=_quantiles(event_rows.event_seconds),
                                    time_bins=_distribution(event_rows.time_bin)),
            both_hurdles=dict(count=int(both.sum()), supported_denominator=len(known),
                              percent_of_supported=100 * both.mean()),
            terminal_after_excursion=dict(
                extension_hit_count=int(extension_hit.sum()),
                extension_hit_then_terminal_nonpositive_count=int(extension_return.sum()),
                extension_hit_then_terminal_nonpositive_percent_of_hits=
                    _percent(extension_return.sum(), extension_hit.sum()),
                extension_hit_then_terminal_nonpositive_percent_of_supported=100 * extension_return.mean(),
                depth_hit_count=int(depth_hit.sum()),
                depth_hit_then_terminal_nonnegative_count=int(depth_recover.sum()),
                depth_hit_then_terminal_nonnegative_percent_of_hits=
                    _percent(depth_recover.sum(), depth_hit.sum()),
                depth_hit_then_terminal_nonnegative_percent_of_supported=100 * depth_recover.mean(),
            ),
            tails=tails, phase_scale_targets=phase_targets,
            label_terminal_mixing=dict(
                definition="States with >=50 rows and >10% terminal<0 and >10% terminal>0",
                qualifying_states=len(mixed), rows_in_qualifying_states=int(mixed["count"].sum()),
                percent_of_supported=_percent(mixed["count"].sum(), len(known)),
                most_frequent_examples=examples,
            ),
        ))
    return _clean(dict(
        version="RELATIVE_EPISODE_SEMANTIC_REVIEW_V1", status="DESCRIPTIVE_TARGET_AUDIT",
        provenance=dict(input=str(source.resolve()), input_manifest_sha256=_sha(source / "manifest.json"),
                        declared_input_artifact_hashes=manifest["artifacts"],
                        implementation_sha256=_sha(__file__),
                        scope="Read prepared origins/targets; no models, policy, target changes, or new source replay"),
        cohort=dict(all_origins=len(origins), all_days=origins.date.nunique(), all_target_rows=len(targets),
                    excluded_main_dates=config["excluded_main_dates"], main_origins=len(main_origins),
                    main_days=main_origins.date.nunique(), main_target_rows=len(frame),
                    first_date=main_origins.date.min(), last_date=main_origins.date.max(),
                    mbo_known_percent=100 * main_origins.x_activity_known.mean()),
        phase_geometry=phase_geometry, horizons=horizons, prefix_candidates=scenes,
        interpretation=dict(
            supported_distinctions=["Additional future depth versus already observed counter-move",
                                    "Expansion beyond the frozen extreme", "First barrier and event-time bin",
                                    "Ordered coarse excursion sizes", "Local versus larger observed direction"],
            omissions=["Terminal position is diagnostic only, not an encoded state component",
                       "Order after the first transition, repeated crossings, and residence duration are omitted",
                       "Top bin >=1.5A collapses all larger excursions",
                       "DRIVE is current retreat<15%, not proof of a smooth trend",
                       "DEEP/EXTEND boundaries have unequal distances whenever prior retreat>0",
                       "MBO is global supported context, not evidence of intent or local price-area defence"],
            next_target_candidate="After completing the frozen comparison, preregister retention/return after expansion; use terminal diagnostics now without changing current labels",
            gallery_selection="Only prefix predicates plus minimum SHA256('semantic-prefix-v1:'+origin_id); no future labels or model results",
            units="Prices and amplitude USD/oz; depth, extension, terminal are oriented distances divided by frozen A; timing in seconds; percent fields explicitly use 0..100",
        ),
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()
    source = ROOT / args.input
    destination = ROOT / args.out
    result = review(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(output=str(destination), main_origins=result["cohort"]["main_origins"],
                         horizons=[h["horizon_seconds"] for h in result["horizons"]],
                         prefix_ids=[s["origin_id"] for s in result["prefix_candidates"]])))


if __name__ == "__main__":
    main()
