"""Independent saved-artifact checks for the post hoc adaptation controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from experiments.mechanical_lab.data import ROOT
from .verify import BASIS, EI, NS, STRATA, IndependentHistory, features, read, same, scores, sha


def verify(directory):
    manifest, protocol = read(directory / "manifest.json"), read(directory / "protocol.json")
    cfg = protocol["config"]
    for name, expected in manifest["artifacts"].items():
        assert sha(directory / name) == expected, f"Control artifact mismatch: {name}"
    for name, expected in manifest["implementation"].items():
        assert sha(ROOT / name) == expected, f"Control implementation mismatch: {name}"
    main = Path(protocol["main_source"])
    main_manifest, main_protocol = read(main / "manifest.json"), read(main / "protocol.json")
    assert sha(main / "manifest.json") == manifest["main_manifest_sha256"] == protocol["main_manifest_sha256"]
    for name, expected in main_manifest["artifacts"].items():
        assert sha(main / name) == expected, f"Main artifact changed: {name}"
    original = Path(main_protocol["source"])
    original_manifest = read(original / "manifest.json")
    assert sha(original / "manifest.json") == main_protocol["source_manifest_sha256"]
    assert sha(original / "predictions.npz") == original_manifest["artifacts"]["predictions.npz"]
    f = pd.read_parquet(main / "observations.parquet")
    old = pd.read_parquet(original / "observations.parquet")
    take = old.horizon.eq(300).to_numpy()
    pd.testing.assert_frame_equal(f, old.loc[take].reset_index(drop=True), check_exact=True)
    with np.load(original / "predictions.npz") as z:
        experts = np.stack([z[e][take] for e in cfg["experts"]], axis=1)
    with np.load(main / "predictions.npz") as z:
        reference = {name: z[name] for name in ("frozen_path", "frozen_pool", "cal_both", "conditional_both", "mix_both")}
    with np.load(directory / "predictions.npz") as z:
        predictions = {name: z[name] for name in z.files}
    with np.load(directory / "coefficients.npz") as z:
        coefficients = {name: z[name] for name in z.files}
    with np.load(directory / "fit_history.npz") as z:
        histories = {name: z[name] for name in z.files}
    base, pool = reference["frozen_path"], reference["frozen_pool"]
    updates = pd.read_parquet(directory / "updates.parquet")
    receipts = pd.read_parquet(directory / "receipts.parquet")
    spec = read(main / "features.json")
    x = features(f, spec)
    y = f.state_index.to_numpy(int)
    test = f.split.eq("test") & ~f.excluded_main
    eval_mask = f.split.ne("train") & ~f.excluded_main
    test_day = min(f.loc[test, "ordinary_session_date"])
    static_clock = int(pd.Timestamp(test_day, tz="UTC").value)
    assert static_clock == protocol["validation_frozen_clock_ns"]
    indexer = IndependentHistory(f)
    first = indexer.first
    first = first[(f.known.iloc[first] & ~f.excluded_main.iloc[first] & f.split.iloc[first].isin(("validation", "test"))).to_numpy()]
    segments, starts = {}, {}
    for day in sorted(indexer.days):
        _, _, metadata = indexer.get(int(pd.Timestamp(day, tz="UTC").value), day, "both")
        prev = metadata["previous_day"]
        segment = segments[prev] if prev is not None else len(starts)
        if prev is None:
            starts[segment] = day
        segments[day] = segment
        expected = dict(segment=segment, start=starts[segment], reset_reason=metadata["reset_reason"])
        assert protocol["segments"][day] == expected
    static_js = first[(f.split.iloc[first].eq("validation") & f.release_ns.iloc[first].lt(static_clock)).to_numpy()]
    assert len(static_js) == protocol["validation_history_rows"]
    assert not receipts.duplicated(["variant", "origin_id"]).any()
    assert updates.snapshot_id.is_unique
    for variant, group in receipts.groupby("variant"):
        expected = f.loc[test if variant.endswith("validation_frozen") else eval_mask, "origin_id"]
        assert sorted(group.origin_id) == sorted(expected)
    lookup = {v: i for i, v in enumerate(f.origin_id)}
    receipt_groups = receipts.groupby("snapshot_id", sort=False).indices
    max_prediction_error, max_mixture_error, checked_queries, checked_fits = 0., 0., 0, 0
    independent_histories = {}
    for u in updates.itertuples(index=False):
        static = u.variant.endswith("validation_frozen")
        mix_variant = u.variant.startswith("mix_")
        if static:
            js = static_js
            assert u.snapshot_ns == static_clock
            expected_query = np.flatnonzero(test.to_numpy())
        else:
            same_segment = f.ordinary_session_date.iloc[first].map(segments).eq(segments[u.market_day]).to_numpy()
            js = first[same_segment & f.release_ns.iloc[first].lt(u.snapshot_ns).to_numpy()]
            same(u.segment, segments[u.market_day], "expanding segment")
            midnight = int(pd.Timestamp(u.market_day, tz="UTC").value)
            hour = (u.snapshot_ns - midnight) // (3600 * NS)
            at = cfg["update_hours_utc"].index(hour)
            end_hour = cfg["update_hours_utc"][at + 1] if at + 1 < len(cfg["update_hours_utc"]) else 24
            expected_query = np.flatnonzero((eval_mask & f.ordinary_session_date.eq(u.market_day)
                                            & f.t_ns.ge(u.snapshot_ns) & f.t_ns.lt(midnight + end_hour * 3600 * NS)).to_numpy())
        np.testing.assert_array_equal(histories[u.snapshot_id], js)
        independent_histories[u.snapshot_id] = js
        assert f.episode_id.iloc[js].is_unique
        assert not len(js) or f.release_ns.iloc[js].lt(u.snapshot_ns).all()
        for col in ("fit_rows", "weight_sum", "effective_n"):
            same(getattr(u, col), len(js), col)
        release = int(f.release_ns.iloc[js].max()) if len(js) else -1
        assert release == u.max_feedback_ns
        counts = {f"{s}/{phase}": int((f.scale.iloc[js].eq(s) & f.phase.iloc[js].eq(phase)).sum())
                  for s, phase in STRATA}
        assert json.loads(u.stratum_counts) == counts
        can_fit = len(js) >= max(cfg["minimum_weight"], cfg["minimum_effective_n"])
        assert u.status in (("FITTED", "OPTIMIZER_REJECTED") if can_fit else ("INSUFFICIENT_SUPPORT",))
        mixture = np.full(len(cfg["experts"]), 1 / len(cfg["experts"]))
        if can_fit and mix_variant:
            means = np.array([scores(experts[js, j], y[js])["structured_loss"].mean() for j in range(len(mixture))])
            rho = min(.75, len(js) / (len(js) + cfg["prior_mass"]))
            mixture = (1 - rho) / len(mixture) + rho * softmax(-.1 * min(len(js), cfg["prior_mass"]) * (means - means.mean()))
            saved = np.array([getattr(u, "w_" + e) for e in cfg["experts"]])
            max_mixture_error = max(max_mixture_error, float(np.max(np.abs(saved - mixture))))
            np.testing.assert_allclose(saved, mixture, rtol=0, atol=2e-14)
        if can_fit and not mix_variant:
            theta = coefficients[u.snapshot_id]
            assert theta.shape == (4, 12) and bool(u.fit_converged) == (u.status == "FITTED")
            hp = softmax(np.log(base[js]) + x[js, :4] @ theta @ BASIS.T, axis=1)
            data_loss = scores(hp, y[js])["structured_loss"].mean()
            penalty = cfg["prior_mass"] / (2 * len(js)) * float((theta ** 2).sum())
            same(u.fit_final_data_loss, data_loss, "control fitted data loss")
            same(u.fit_final_objective, data_loss + penalty, "control objective")
            same(u.fit_penalty, penalty, "control penalty")
            checked_fits += 1
        r = receipts.iloc[receipt_groups[u.snapshot_id]]
        q = np.array([lookup[o] for o in r.origin_id])
        np.testing.assert_array_equal(q, expected_query)
        np.testing.assert_array_equal(r.t_ns, f.t_ns.iloc[q])
        np.testing.assert_array_equal(r.market_day, f.ordinary_session_date.iloc[q])
        np.testing.assert_array_equal(r.date, f.date.iloc[q])
        assert (r.snapshot_ns == u.snapshot_ns).all() and (r.max_feedback_ns == release).all()
        assert (r.max_feedback_ns < r.snapshot_ns).all() and (r.t_ns >= r.snapshot_ns).all()
        episodes = set(f.episode_id.iloc[js])
        reasons = np.array([u.status if u.status != "FITTED" else
                            "QUERY_EPISODE_IN_HISTORY" if f.episode_id.iloc[i] in episodes else
                            "STRATUM_SUPPORT" if counts[f"{f.scale.iloc[i]}/{f.phase.iloc[i]}"] < cfg["minimum_query_stratum_episodes"] else ""
                            for i in q])
        eligible = reasons == ""
        np.testing.assert_array_equal(r.fallback_reason, reasons)
        np.testing.assert_array_equal(r.adapted, eligible)
        np.testing.assert_array_equal(r.stratum_episodes, [counts[f"{f.scale.iloc[i]}/{f.phase.iloc[i]}"] for i in q])
        expected_p = (pool if mix_variant else base)[q].copy()
        if eligible.any():
            qs = q[eligible]
            expected_p[eligible] = (sum(experts[qs, j] * mixture[j] for j in range(len(mixture))) if mix_variant else
                                    softmax(np.log(base[qs]) + x[qs, :4] @ coefficients[u.snapshot_id] @ BASIS.T, axis=1))
        saved = predictions[u.variant][q]
        max_prediction_error = max(max_prediction_error, float(np.max(np.abs(saved - expected_p))))
        np.testing.assert_allclose(saved, expected_p, rtol=0, atol=5e-13)
        checked_queries += len(q)

    projection_errors = {}
    event_base = np.column_stack([base[:, EI == e].sum(1) for e in range(3)])
    for name in ("cal_both", "conditional_both"):
        q = reference[name]
        event_adapted = np.column_stack([q[:, EI == e].sum(1) for e in range(3)])
        expected = np.empty_like(q)
        for e in range(3):
            expected[:, EI == e] = q[:, EI == e] / event_adapted[:, e, None] * event_base[:, e, None]
        saved = predictions[name + "_preserve_event"]
        np.testing.assert_allclose(saved, expected, rtol=0, atol=5e-15)
        after = np.column_stack([saved[:, EI == e].sum(1) for e in range(3)])
        np.testing.assert_allclose(after, event_base, rtol=0, atol=1e-15)
        projection_errors[name + "_preserve_event"] = float(np.max(np.abs(after - event_base)))
        good = f.known.to_numpy()
        before_score, after_score = scores(base[good], y[good]), scores(saved[good], y[good])
        for metric in ("event_nll", "none_brier", "conditional_transition_nll", "conditional_transition_accuracy"):
            np.testing.assert_allclose(before_score[metric], after_score[metric], atol=2e-14, rtol=0, equal_nan=True)
    for name, p in predictions.items():
        assert p.shape == (len(f), 73) and np.isfinite(p).all() and (p > 0).all()
        np.testing.assert_allclose(p.sum(1), 1., atol=2e-14, rtol=0)
        if name.endswith("validation_frozen"):
            np.testing.assert_array_equal(p[~test], (pool if name.startswith("mix_") else base)[~test])
        elif name == "cal_expanding":
            np.testing.assert_array_equal(p[~eval_mask], base[~eval_mask])
    combined = {**reference, **predictions}
    metrics_checked, metric_error = 0, 0.
    for table in (pd.read_csv(directory / "metrics.csv"), pd.read_parquet(directory / "daily.parquet")):
        for row in table.itertuples(index=False):
            mask = f.split.eq(row.split) & ~f.excluded_main
            if hasattr(row, "date"):
                mask &= f.date.eq(row.date)
            known = mask & f.known
            same(row.n, int(known.sum()), "metric rows")
            same(row.unknown, int((mask & ~f.known).sum()), "metric unknown")
            for metric, values in scores(combined[row.variant][known], y[known]).items():
                result = float(np.nanmean(values))
                same(getattr(row, metric), result, "control metric " + metric)
                metric_error = max(metric_error, abs(getattr(row, metric) - result))
                metrics_checked += 1

    # Real causal-prefix refits at two fits; future labels/features changed.
    from .learner import SemanticTilt
    chosen = [updates.loc[updates.variant.eq("cal_validation_frozen")].iloc[0],
              updates.loc[updates.variant.eq("cal_expanding") & updates.status.eq("FITTED")].iloc[-1]]
    refits = []
    for u in chosen:
        js = independent_histories[u.snapshot_id]
        future = f.release_ns.ge(u.snapshot_ns).to_numpy()
        poisoned = f.copy()
        poisoned.loc[future, "state_index"] = 72
        poisoned.loc[future, spec["columns"]] = 1e12
        prefix = f.loc[f.t_ns.lt(u.snapshot_ns)]
        assert np.all(js < len(prefix))
        xx = features(poisoned, spec)
        fitted = SemanticTilt().fit(base[js], xx[js, :4], poisoned.state_index.to_numpy(int)[js],
                                    prior_mass=cfg["prior_mass"], max_iter=cfg["max_iter"])
        error = float(np.max(np.abs(fitted.theta_ - coefficients[u.snapshot_id])))
        np.testing.assert_allclose(fitted.theta_, coefficients[u.snapshot_id], rtol=0, atol=1e-10)
        refits.append(dict(snapshot_id=u.snapshot_id, fit_rows=len(js), poisoned_rows=int(future.sum()),
                           prefix_rows=len(prefix), max_theta_error=error, optimizer_reused=True))
    result = dict(status="PASS", post_hoc=True, new_blind_evidence=False, target_changed=False,
                  main_artifacts_unchanged=True, control_manifest_sha256=sha(directory / "manifest.json"),
                  verifier_sha256=sha(Path(__file__)), source_rows=len(f), snapshots_verified=len(updates),
                  independent_saved_histories_verified=len(histories), coefficient_objectives_verified=checked_fits,
                  query_receipts_verified=checked_queries, validation_static_history_rows=len(static_js),
                  validation_static_clock_ns=static_clock, validation_static_no_test_feedback=True,
                  expanding_segment_maturity_and_own_episode_guards_verified=True,
                  max_prediction_reconstruction_error=max_prediction_error, max_mixture_weight_error=max_mixture_error,
                  event_preservation_max_abs_errors=projection_errors, preserved_event_scores_verified=True,
                  metric_values_recomputed=metrics_checked, max_metric_error=metric_error, future_poison_refits=refits,
                  limitations=["Post hoc controls prompted by main findings, on the same researched archive.",
                               "Static validation calibration deliberately transfers unchanged across later contract boundaries.",
                               "Event projection preserves the frozen event probabilities; it does not improve their directional information.",
                               "Refits reuse the learner optimizer; source selection, projection, prediction reconstruction and scores are independently recomputed."])
    (directory / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", default="research_results/adaptive_learning_v1/study_v1/controls_v1")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = verify(ROOT / args.controls)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
