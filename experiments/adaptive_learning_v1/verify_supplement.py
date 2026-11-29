"""Verify the final fixed mass/shuffle supplement without additional training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from experiments.mechanical_lab.data import ROOT
from .verify import BASIS, EI, STRATA, IndependentHistory, features, read, same, scores, sha


def load_npz(path):
    with np.load(path) as source:
        return {key: source[key] for key in source.files}


def verify(directory):
    manifest, protocol = read(directory / "manifest.json"), read(directory / "protocol.json")
    cfg = protocol["config"]
    for filename, expected in manifest["artifacts"].items():
        assert sha(directory / filename) == expected, filename
    for filename, expected in manifest["implementation"].items():
        assert sha(ROOT / filename) == expected, filename
    main, prior = Path(protocol["main_source"]), Path(protocol["prior_controls_source"])
    for source, field in ((main, "main_manifest_sha256"), (prior, "prior_controls_manifest_sha256")):
        assert sha(source / "manifest.json") == protocol[field] == manifest[field]
        for filename, expected in read(source / "manifest.json")["artifacts"].items():
            assert sha(source / filename) == expected, f"Earlier artifact changed: {filename}"
    f = pd.read_parquet(main / "observations.parquet")
    assert f.horizon.eq(300).all() and f.origin_id.is_unique
    with np.load(main / "predictions.npz") as source:
        reference = {k: source[k] for k in ("frozen_path", "cal_both", "conditional_both_shuffled")}
    with np.load(prior / "predictions.npz") as source:
        reference.update({k: source[k] for k in ("cal_both_preserve_event", "conditional_both_preserve_event")})
    predictions = load_npz(directory / "predictions.npz")
    histories = load_npz(directory / "fit_history.npz")
    weights = load_npz(directory / "fit_weights.npz")
    coefficients = load_npz(directory / "coefficients.npz")
    updates = pd.read_parquet(directory / "updates.parquet")
    receipts = pd.read_parquet(directory / "receipts.parquet")
    x = features(f, read(main / "features.json"))
    y = f.state_index.to_numpy(int)
    base = reference["frozen_path"]
    test = f.split.eq("test") & ~f.excluded_main
    query = np.flatnonzero(test.to_numpy())
    cutoff = int(pd.Timestamp(min(f.loc[test, "ordinary_session_date"]), tz="UTC").value)
    assert cutoff == protocol["fit_clock_ns"]
    first = IndependentHistory(f).first
    selected = (f.known.iloc[first] & ~f.excluded_main.iloc[first] & f.split.iloc[first].eq("validation")
                & f.release_ns.iloc[first].lt(cutoff)).to_numpy()
    full = first[selected]
    last_dates = sorted(f.ordinary_session_date.iloc[full].unique())[-2:]
    recent = full[f.ordinary_session_date.iloc[full].isin(last_dates).to_numpy()]
    assert last_dates == protocol["last2_validation_dates"]
    assert len(recent) == protocol["last2_validation_rows"] and len(full) == protocol["all_validation_rows"]
    expected_histories = {"cal_validation_last2_frozen": recent, "cal_validation_matched_mass": full}
    expected_weights = {"cal_validation_last2_frozen": np.ones(len(recent)),
                        "cal_validation_matched_mass": np.full(len(full), len(recent) / len(full))}
    assert set(histories) == set(weights) == set(coefficients) == set(expected_histories)
    assert updates.snapshot_id.is_unique and len(updates) == 2
    assert not receipts.duplicated(["variant", "origin_id"]).any()
    max_reconstruction_error, checked_receipts = 0., 0
    support_summary = {}
    for u in updates.itertuples(index=False):
        key = u.variant
        assert u.snapshot_id == key and u.snapshot_ns == cutoff
        js, w = expected_histories[key], expected_weights[key]
        np.testing.assert_array_equal(histories[key], js)
        np.testing.assert_array_equal(weights[key], w)
        assert f.episode_id.iloc[js].is_unique and f.split.iloc[js].eq("validation").all()
        assert f.release_ns.iloc[js].lt(cutoff).all()
        mass, ess = float(w.sum()), float(w.sum() ** 2 / (w @ w))
        same(u.weight_sum, mass, "weight sum")
        same(u.effective_n, ess, "effective sample size")
        same(u.fit_rows, len(js), "history rows")
        same(u.fit_ridge_coefficient, cfg["prior_mass"] / mass, "ridge")
        same(mass, len(recent), "matched history weight mass")
        same(ess, len(js), "uniform-weight ESS equals distinct source count")
        assert u.status == "FITTED" and u.fit_converged
        assert u.max_feedback_ns == int(f.release_ns.iloc[js].max()) < cutoff
        theta = coefficients[key]
        assert theta.shape == (4, 12)
        hp = softmax(np.log(base[js]) + x[js, :4] @ theta @ BASIS.T, axis=1)
        data_score = float(np.average(scores(hp, y[js])["structured_loss"], weights=w))
        penalty = cfg["prior_mass"] / (2 * mass) * float((theta ** 2).sum())
        same(u.fit_final_data_loss, data_score, "weighted data loss")
        same(u.fit_penalty, penalty, "penalty")
        same(u.fit_final_objective, data_score + penalty, "fit objective")
        support = {}
        for scale, phase in STRATA:
            mask = (f.scale.iloc[js].eq(scale) & f.phase.iloc[js].eq(phase)).to_numpy()
            sw = w[mask]
            support[f"{scale}/{phase}"] = dict(rows=int(mask.sum()), mass=float(sw.sum()),
                                               ess=float(sw.sum() ** 2 / (sw @ sw)) if len(sw) else 0.)
        saved_support = json.loads(u.strata)
        for stratum, values in support.items():
            for field, value in values.items():
                same(saved_support[stratum][field], value, stratum + "/" + field)
        r = receipts.loc[receipts.variant.eq(key)]
        np.testing.assert_array_equal(r.origin_id, f.origin_id.iloc[query])
        np.testing.assert_array_equal(r.t_ns, f.t_ns.iloc[query])
        np.testing.assert_array_equal(r.date, f.date.iloc[query])
        assert (r.snapshot_id == key).all() and (r.snapshot_ns == cutoff).all()
        assert (r.max_feedback_ns == u.max_feedback_ns).all()
        np.testing.assert_allclose(r.weight_sum, mass, atol=1e-12, rtol=0)
        np.testing.assert_allclose(r.effective_n, ess, atol=1e-12, rtol=0)
        episodes = set(f.episode_id.iloc[js])
        reasons = []
        sm, se = [], []
        for i in query:
            st = support[f"{f.scale.iloc[i]}/{f.phase.iloc[i]}"]
            reasons.append("QUERY_EPISODE_IN_HISTORY" if f.episode_id.iloc[i] in episodes else
                           "STRATUM_SUPPORT" if min(st["mass"], st["ess"]) < cfg["minimum_query_stratum_episodes"] else "")
            sm.append(st["mass"])
            se.append(st["ess"])
        eligible = np.array(reasons) == ""
        np.testing.assert_array_equal(r.adapted, eligible)
        np.testing.assert_array_equal(r.fallback_reason, reasons)
        np.testing.assert_allclose(r.stratum_weight, sm, atol=1e-12, rtol=0)
        np.testing.assert_allclose(r.stratum_effective_n, se, atol=1e-12, rtol=0)
        expected = base[query].copy()
        qs = query[eligible]
        expected[eligible] = softmax(np.log(base[qs]) + x[qs, :4] @ theta @ BASIS.T, axis=1)
        saved = predictions[key][query]
        np.testing.assert_allclose(saved, expected, atol=5e-13, rtol=0)
        np.testing.assert_array_equal(predictions[key][~test], base[~test])
        max_reconstruction_error = max(max_reconstruction_error, float(np.max(np.abs(saved - expected))))
        checked_receipts += len(query)
        support_summary[key] = dict(rows=len(js), weight_sum=mass, effective_n=ess,
                                    ridge_coefficient=cfg["prior_mass"] / mass,
                                    dates=sorted(f.ordinary_session_date.iloc[js].unique()))

    q = reference["conditional_both_shuffled"]
    event_q = np.column_stack([q[:, EI == e].sum(1) for e in range(3)])
    event_base = np.column_stack([base[:, EI == e].sum(1) for e in range(3)])
    expected = np.empty_like(q)
    for e in range(3):
        expected[:, EI == e] = q[:, EI == e] / event_q[:, e, None] * event_base[:, e, None]
    projected = predictions["conditional_both_shuffled_preserve_event"]
    np.testing.assert_allclose(projected, expected, atol=5e-15, rtol=0)
    event_after = np.column_stack([projected[:, EI == e].sum(1) for e in range(3)])
    event_error = float(np.max(np.abs(event_after - event_base)))
    np.testing.assert_allclose(event_after, event_base, atol=1.1e-15, rtol=0)
    known = f.known.to_numpy()
    base_scores = scores(base[known], y[known])
    projected_scores = scores(projected[known], y[known])
    for metric in ("event_nll", "none_brier", "conditional_transition_nll", "conditional_transition_accuracy"):
        np.testing.assert_allclose(projected_scores[metric], base_scores[metric], atol=2e-14, rtol=0, equal_nan=True)
    for key, p in predictions.items():
        assert p.shape == (len(f), 73) and np.isfinite(p).all() and (p > 0).all(), key
        np.testing.assert_allclose(p.sum(1), 1., atol=2e-14, rtol=0)
    combined = {**reference, **predictions}
    metric_checks, max_metric_error = 0, 0.
    for table in (pd.read_csv(directory / "metrics.csv"), pd.read_parquet(directory / "daily.parquet")):
        for row in table.itertuples(index=False):
            assert row.split == "test" and row.horizon == 300
            mask = test.copy()
            if hasattr(row, "date"):
                mask &= f.date.eq(row.date)
            usable = mask & f.known
            same(row.n, int(usable.sum()), "metric n")
            same(row.unknown, int((mask & ~f.known).sum()), "metric unknown")
            for metric, values in scores(combined[row.variant][usable], y[usable]).items():
                value = float(np.nanmean(values))
                same(getattr(row, metric), value, "supplement metric " + metric)
                max_metric_error = max(max_metric_error, abs(getattr(row, metric) - value))
                metric_checks += 1
    result = dict(status="PASS", post_hoc=True, new_blind_evidence=False, target_changed=False,
                  main_and_prior_controls_unchanged=True, source_rows=len(f), fit_clock_ns=cutoff,
                  history_weights_cutoff_and_first_episode_verified=True, static_support=support_summary,
                  query_receipts_verified=checked_receipts, calibration_models_verified=2,
                  no_future_or_test_feedback=True, weighted_mass_and_ess_guards_verified=True,
                  max_prediction_reconstruction_error=max_reconstruction_error,
                  projection_event_mass_max_error=event_error, preserved_event_scores_verified=True,
                  metric_values_recomputed=metric_checks, max_metric_error=max_metric_error,
                  verifier_sha256=sha(Path(__file__)), supplement_manifest_sha256=sha(directory / "manifest.json"),
                  limitations=["Final fixed post hoc supplement on the same archive; no blind confirmation.",
                               "Equal total weight matches ridge strength; ESS and session composition remain different.",
                               "Static last-two-validation history is not the same buffer as each rolling two-session query.",
                               "Saved coefficients were reconstructed and scored; no additional models were trained by this verifier."])
    (directory / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", default="research_results/adaptive_learning_v1/study_v1/controls_v2")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = verify(ROOT / args.supplement)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
