"""Reconstruct saved forecasts, adaptation, and scores independently of training.

No source-market rehash or refit is performed. The audited prepared inputs and
saved numeric parameters are sufficient to reproduce what each forecast said.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.mechanical_lab.data import ROOT, digest

NS = 1_000_000_000
CATALOG = [("NONE", -1, 0, 0)] + [
    (event, timing, depth, extension)
    for event in ("DEEP", "EXTEND") for timing in range(3)
    for depth in range(4) for extension in range(4)
    if (event == "DEEP" and depth >= 1) or (event == "EXTEND" and extension >= 1)
]
EVENT_TIMES = [("NONE", -1)] + [(e, t) for e in ("DEEP", "EXTEND") for t in range(3)]
EVENT_INDEX = np.array([("NONE", "DEEP", "EXTEND").index(x[0]) for x in CATALOG])
TIME_INDEX = np.array([EVENT_TIMES.index(x[:2]) for x in CATALOG])
DEPTH_INDEX = np.array([x[2] for x in CATALOG])
EXTENSION_INDEX = np.array([x[3] for x in CATALOG])
GROUPS = {
    "geometry": ("x_geo_", "x_activity_"),
    "path": ("x_geo_", "x_activity_", "x_path_"),
    "context": ("x_geo_", "x_activity_", "x_path_", "x_context_", "x_memory_"),
    "schedule": ("x_geo_", "x_activity_", "x_path_", "x_context_", "x_memory_", "x_clock_"),
    "mbo": ("x_geo_", "x_activity_", "x_path_", "x_context_", "x_memory_", "x_clock_", "x_mbo_"),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checked(path, expected):
    actual = digest(path)
    assert actual == expected, "Artifact drift: " + str(path)
    return actual


def close(actual, expected, name, tolerance=1e-10):
    assert np.allclose(actual, expected, rtol=0, atol=tolerance, equal_nan=True), name


def marginals(p):
    # Each marginal is an explicit sum over the independently defined catalog.
    event = np.column_stack([p[:, EVENT_INDEX == j].sum(1) for j in range(3)])
    timing = np.column_stack([p[:, TIME_INDEX == j].sum(1) for j in range(7)])
    depth = np.column_stack([p[:, DEPTH_INDEX <= j].sum(1) for j in range(3)])
    extension = np.column_stack([p[:, EXTENSION_INDEX <= j].sum(1) for j in range(3)])
    return event, timing, depth, extension


def scores(p, y):
    event, timing, depth, extension = marginals(p)
    rows = np.arange(len(y))
    floor = 1e-15
    joint = -np.log(np.maximum(floor, p[rows, y]))
    transition = -np.log(np.maximum(floor, timing[rows, TIME_INDEX[y]]))
    depth_score = ((depth - (DEPTH_INDEX[y, None] <= np.arange(3))) ** 2).mean(1)
    extension_score = ((extension - (EXTENSION_INDEX[y, None] <= np.arange(3))) ** 2).mean(1)
    seen = EVENT_INDEX[y] > 0
    conditional = event[:, 1:] / np.maximum(floor, event[:, 1:].sum(1, keepdims=True))
    conditional_nll = np.full(len(y), np.nan)
    conditional_acc = conditional_nll.copy()
    conditional_nll[seen] = -np.log(np.maximum(floor, conditional[rows[seen], EVENT_INDEX[y[seen]] - 1]))
    conditional_acc[seen] = conditional[seen].argmax(1) + 1 == EVENT_INDEX[y[seen]]
    return dict(joint_nll=joint, transition_nll=transition, depth_rps=depth_score,
        extension_rps=extension_score,
        structured_loss=.25 * joint + transition + .5 * depth_score + .5 * extension_score,
        event_nll=-np.log(np.maximum(floor, event[rows, EVENT_INDEX[y]])),
        conditional_transition_nll=conditional_nll, conditional_transition_accuracy=conditional_acc,
        none_brier=(event[:, 0] - (EVENT_INDEX[y] == 0)) ** 2)


def transformed(frame, receipt):
    raw = frame[receipt["columns"]].to_numpy(float)
    missing = ~np.isfinite(raw)
    filled = np.where(missing, np.array(receipt["median"]), raw)
    standardized = (filled - np.array(receipt["mean"])) / np.array(receipt["std"])
    return np.concatenate([standardized.clip(-receipt["clip"], receipt["clip"]), missing.astype(float)], axis=1)


def independent_adaptation(p, f, cfg):
    """Batch cell/date reconstruction; no streaming queue implementation reused."""
    event_prob = marginals(p)[0]
    result = p.copy()
    dates = sorted(f.date.unique())
    prior_date = {date: dates[i - 1] if i else "" for i, date in enumerate(dates)}
    segments = {}
    serial = 0
    previous = None
    for date in dates:
        symbol = f.loc[f.date.eq(date), "symbol"].iloc[0]
        if previous and (symbol != previous[1] or (pd.Timestamp(date) - pd.Timestamp(previous[0])).days > 4):
            serial += 1
        segments[date] = serial
        previous = date, symbol
    fs = f.assign(_segment=f.date.map(segments))
    allowed = f.known & f.split.ne("train") & ~f.excluded_main
    observations = np.where(f.known, EVENT_INDEX[np.maximum(0, f.state_index.to_numpy(int))], -1)
    receipt_rows = []
    decisions = fs[fs.split.ne("train")]
    distinct_pool_checks = 0
    for (date, scale, phase, horizon, segment), group in decisions.groupby(
        ["date", "scale", "phase", "horizon", "_segment"], sort=True
    ):
        pool = fs.loc[allowed & fs.date.isin([date, prior_date[date]]) & fs.scale.eq(scale)
                      & fs.phase.eq(phase) & fs.horizon.eq(horizon) & fs._segment.eq(segment)]
        pool = pool.sort_values("release_ns", kind="stable")
        assert pool.episode_id.is_unique, "Repeated episode in independently rebuilt feedback cell"
        distinct_pool_checks += 1
        indices = pool.index.to_numpy(int)
        due = pool.release_ns.to_numpy(np.int64)
        counts = np.searchsorted(due, group.t_ns.to_numpy(np.int64), side="left")
        observed_prefix = np.vstack([np.zeros(3), np.cumsum(np.eye(3)[observations[indices]], axis=0)])
        expected_prefix = np.vstack([np.zeros(3), np.cumsum(event_prob[indices], axis=0)])
        for i, count in zip(group.index, counts):
            changed = bool(count >= cfg["minimum_episodes"])
            maximum = int(due[count - 1]) if changed else -1
            if changed:
                pseudo = cfg["prior_episodes"] / 3
                ratio = ((observed_prefix[count] + pseudo) / (expected_prefix[count] + pseudo)).clip(.25, 4)
                result[i] = p[i] * ratio[EVENT_INDEX]
                result[i] /= result[i].sum()
                assert maximum < int(f.t_ns.iloc[i])
            receipt_rows.append(dict(origin_id=f.origin_id.iloc[i], horizon=int(horizon),
                t_ns=int(f.t_ns.iloc[i]), date=date, history_episodes=int(count), changed=changed,
                max_feedback_ns=maximum, oldest_date=pool.date.iloc[0] if count else None,
                segment=int(segment)))
    receipt = pd.DataFrame(receipt_rows).sort_values(["origin_id", "horizon"]).reset_index(drop=True)
    return result, receipt, distinct_pool_checks


def verify(source, study, sample_rows=400):
    started = time.perf_counter()
    source, study = Path(source), Path(study)
    manifest, input_manifest = read(study / "manifest.json"), read(source / "manifest.json")
    assert manifest["status"] == "EXPLORATORY_PROBABILITY_STUDY"
    checked(source / "manifest.json", manifest["input_manifest_sha256"])
    for name, expected in manifest["artifacts"].items():
        checked(study / name, expected)
    for name, expected in input_manifest["artifacts"].items():
        checked(source / name, expected)
    implementation_drift = []
    for name, expected in manifest["implementation"].items():
        if digest(ROOT / name) != expected:
            implementation_drift.append(name)
    # Report/assembly work may proceed after a fit. Only code that determines
    # numerical forecasts and scores must match this study's frozen version.
    numerical_drift = [name for name in implementation_drift
                       if Path(name).name in {"loss.py", "model.py", "study.py"}]
    assert not numerical_drift, numerical_drift
    protocol = read(study / "protocol.json")
    checked(source / "manifest.json", protocol["input_manifest_sha256"])
    cfg = protocol["config"]
    f = pd.read_parquet(study / "observations.parquet")
    original = pd.read_parquet(source / "origins.parquet")
    labels = pd.read_parquet(source / "targets.parquet")
    rebuilt = original.merge(labels.drop(columns=["episode_id", "date"]), on="origin_id", validate="one_to_many")
    rebuilt = rebuilt.sort_values(["t_ns", "scale", "phase", "horizon"], kind="stable").reset_index(drop=True)
    rebuilt["x_geo_horizon"] = np.log(rebuilt.horizon / 300)
    rebuilt["split"] = rebuilt.date.map(protocol["nominal_split"])
    rebuilt["excluded_main"] = rebuilt.date.isin(cfg["excluded_main_dates"])
    pd.testing.assert_frame_equal(f, rebuilt, check_exact=True)
    assert len(f) == manifest["rows"]
    cutoff = int(protocol["training_cutoff_ns"])
    training = f.split.eq("train") & f.known & ~f.excluded_main & f.release_ns.lt(cutoff)
    train = f.loc[training]
    assert len(train) == manifest["training_rows"]
    assert int(train.release_ns.max()) == protocol["max_training_release_ns"] < cutoff
    assert set(train.date).isdisjoint(set(f.loc[f.split.ne("train"), "date"]))
    from .loss import STATES  # Compare catalogs; all scoring below is independent.
    assert list(STATES) == CATALOG and len(CATALOG) == 73
    ytrain = train.state_index.to_numpy(int)
    frequencies = np.bincount(ytrain, minlength=73).astype(float)
    prior = (frequencies + 1 / 73) / (len(train) + 1)
    centered_log_prior = np.log(prior) - np.log(prior).mean()
    fits, transforms = read(study / "fits.json"), read(study / "transforms.json")
    parameters = np.load(study / "model_parameters.npz")
    with np.load(study / "predictions.npz") as saved:
        predictions = {name: saved[name].copy() for name in saved.files}
    assert list(predictions) == manifest["variants"]
    assert set(fits) == set(transforms) == {*GROUPS, "mbo_joint_nll"}
    failures = [name for name, fit in fits.items() if not fit["converged"] or fit["status"] != 0]
    assert not failures, "Non-converged fits: " + str(failures)
    picked = np.linspace(0, len(f) - 1, min(sample_rows, len(f)), dtype=int)
    reconstruction = []
    with threadpool_limits(limits=2):
        for name, receipt in transforms.items():
            group = "mbo" if name == "mbo_joint_nll" else name
            columns = [c for c in f if c.startswith(GROUPS[group])]
            assert receipt["columns"] == columns
            assert all(c in original or c == "x_geo_horizon" for c in columns)
            assert not any(any(bad in c for bad in ("target_", "future_", "outcome_", "state_index", "release_ns")) for c in columns)
            raw = train[columns].to_numpy(float)
            medians = np.array([np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0 for column in raw.T])
            filled = np.where(np.isfinite(raw), raw, medians)
            standard_deviations = filled.std(0)
            standard_deviations[standard_deviations < 1e-6] = 1
            close(receipt["median"], medians, name + " training medians", 1e-12)
            close(receipt["mean"], filled.mean(0), name + " training means", 1e-12)
            close(receipt["std"], standard_deviations, name + " training scales", 1e-12)
            assert receipt["clip"] == 8
            coefficients = parameters[name + "_coef"]
            intercept = parameters[name + "_intercept"]
            assert coefficients.shape == (2 * len(columns), 73) and intercept.shape == (73,)
            assert np.isfinite(coefficients).all() and np.isfinite(intercept).all()
            z = transformed(f.iloc[picked], receipt) @ coefficients + intercept
            exponent = np.exp(z - z.max(1, keepdims=True))
            recovered = exponent / exponent.sum(1, keepdims=True)
            error = float(np.max(np.abs(recovered - predictions[name][picked])))
            assert error <= 1e-12, name + " reconstructed probability"
            fit = fits[name]
            assert fit["n_rows"] == len(train) and fit["n_features"] == coefficients.shape[0]
            assert fit["n_states"] == 73 and fit["iterations"] <= fit["max_iter"]
            assert fit["final_objective"] < fit["initial_objective"]
            data_scores = scores(predictions[name][training], ytrain)
            loss_name = "joint_nll" if name == "mbo_joint_nll" else "structured_loss"
            data_loss = float(data_scores[loss_name].mean())
            coefficient_penalty = .5 * fit["l2"] * np.square(coefficients).sum()
            intercept_penalty = .5 * fit["intercept_prior_l2"] * np.square(intercept - centered_log_prior).sum()
            close(data_loss, fit["final_data_loss"], name + " training score")
            close(coefficient_penalty, fit["coefficient_penalty"], name + " coefficient penalty")
            close(intercept_penalty, fit["intercept_penalty"], name + " intercept penalty")
            close(data_loss + coefficient_penalty + intercept_penalty, fit["final_objective"], name + " objective")
            # Reconstruct stationarity from probabilities and proper-score
            # derivatives, independently of the optimizer's objective helper.
            train_probability = predictions[name][training]
            logit_gradient = train_probability.copy()
            logit_gradient[np.arange(len(train)), ytrain] -= 1
            if name != "mbo_joint_nll":
                logit_gradient *= .25
                matching_time = TIME_INDEX[None, :] == TIME_INDEX[ytrain, None]
                conditional_probability = train_probability * matching_time
                conditional_probability /= conditional_probability.sum(1, keepdims=True)
                logit_gradient += train_probability - conditional_probability
                for bin_index in (DEPTH_INDEX, EXTENSION_INDEX):
                    projection = (bin_index[:, None] <= np.arange(3)).astype(float)
                    error_cdf = train_probability @ projection - projection[ytrain]
                    probability_gradient = error_cdf @ projection.T / 3
                    logit_gradient += train_probability * (probability_gradient -
                        (train_probability * probability_gradient).sum(1, keepdims=True))
            logit_gradient /= len(train)
            coefficient_gradient = transformed(train, receipt).T @ logit_gradient + fit["l2"] * coefficients
            intercept_gradient = logit_gradient.sum(0) + fit["intercept_prior_l2"] * (intercept - centered_log_prior)
            max_gradient = float(max(np.abs(coefficient_gradient).max(), np.abs(intercept_gradient).max()))
            close(max_gradient, fit["max_abs_gradient"], name + " final gradient", 1e-10)
            reconstruction.append(dict(variant=name, rows=len(picked), max_abs_probability_error=error,
                converged=fit["converged"], optimizer_message=fit["message"], iterations=fit["iterations"],
                max_abs_gradient=fit["max_abs_gradient"], independently_recomputed_max_abs_gradient=max_gradient))
    close(predictions["frequency"], np.broadcast_to(prior, predictions["frequency"].shape), "training frequency control", 1e-12)
    adaptations = []
    for base in ("geometry", "mbo"):
        recovered, receipts, cells = independent_adaptation(predictions[base], f, cfg["adaptation"])
        saved_receipts = pd.read_parquet(study / (base + "_adaptation.parquet"))
        saved_receipts = saved_receipts.sort_values(["origin_id", "horizon"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(receipts, saved_receipts, check_exact=True)
        error = float(np.max(np.abs(recovered - predictions[base + "_recent2"])))
        assert error <= 1e-12
        adaptations.append(dict(variant=base + "_recent2", forecast_rows=len(f), receipts=len(receipts),
            distinct_episode_cells=cells, changed=int(receipts.changed.sum()), max_abs_probability_error=error,
            strict_maturity_and_distinct_episode_support=True))

    # One real prefix is rerun through the actual adapter as well. Alter every
    # later target and forecast, then prove the past output remains identical.
    from .study import adapt
    prefix_cutoff = int(pd.Timestamp("2026-08-24T12:00:00Z").value)
    prefix_mask = f.t_ns.le(prefix_cutoff).to_numpy()
    base = predictions["geometry"]
    prefix, _ = adapt(base[prefix_mask], f.loc[prefix_mask].reset_index(drop=True), cfg["adaptation"])
    close(prefix, predictions["geometry_recent2"][prefix_mask], "actual adapter prefix", 1e-12)
    corrupted_frame = f.copy()
    future = ~prefix_mask
    corrupt_known = future & f.known.to_numpy(bool)
    corrupted_frame.loc[corrupt_known, "state_index"] = (f.loc[corrupt_known, "state_index"].to_numpy(int) + 1) % 73
    corrupted_prob = base.copy()
    corrupted_prob[future] = np.roll(corrupted_prob[future], 17, axis=1)
    changed, _ = adapt(corrupted_prob, corrupted_frame, cfg["adaptation"])
    close(changed[prefix_mask], predictions["geometry_recent2"][prefix_mask], "future labels/predictions cannot alter prefix", 1e-12)

    known = f.known.to_numpy(bool)
    numerical = []
    cached_scores = {}
    coherence = []
    for name, p in predictions.items():
        assert p.shape == (len(f), 73) and np.isfinite(p).all() and (p >= 0).all()
        normalization_error = float(np.max(np.abs(p.sum(1) - 1)))
        assert normalization_error <= 1e-12
        selected = p[known, f.loc[known, "state_index"].to_numpy(int)]
        numerical.append(dict(variant=name, minimum_probability=float(p.min()),
            true_state_probabilities_below_scoring_floor=int((selected < 1e-15).sum()),
            max_normalization_error=normalization_error))
        known_scores = scores(p[known], f.loc[known, "state_index"].to_numpy(int))
        cached_scores[name] = {key: np.full(len(f), np.nan) for key in known_scores}
        for key, value in known_scores.items():
            cached_scores[name][key][known] = value
        _, _, depth_cdf, extension_cdf = marginals(p)
        short = f.index[f.horizon.eq(300) & f.split.eq("test") & ~f.excluded_main]
        long_lookup = f[f.horizon.eq(900)].reset_index().set_index("origin_id")["index"]
        long = long_lookup.loc[f.origin_id.iloc[short]].to_numpy(int)
        delta_depth = depth_cdf[long] - depth_cdf[short]
        delta_extension = extension_cdf[long] - extension_cdf[short]
        coherence.append(dict(variant=name, pairs=len(short), depth_violations=int((delta_depth > 1e-8).sum()),
            extension_violations=int((delta_extension > 1e-8).sum()), comparisons=3 * len(short),
            maximum_depth_violation=float(delta_depth.max()), maximum_extension_violation=float(delta_extension.max())))
    for actual, expected in zip(numerical, read(study / "prediction_numerics.json")):
        assert actual["variant"] == expected["variant"]
        for key in actual.keys() - {"variant"}:
            close(actual[key], expected[key], "probability numeric " + key, 1e-12)
    for actual, expected in zip(coherence, read(study / "cross_horizon_prediction_coherence.json")):
        assert actual["variant"] == expected["variant"]
        for key in actual.keys() - {"variant"}:
            close(actual[key], expected[key], "cross-horizon " + key, 1e-12)

    def check_metric_row(row, selected):
        valid = selected & known
        assert int(valid.sum()) == row["n"]
        assert int((selected & ~known).sum()) == row["unknown"]
        assert f.loc[valid, "date"].nunique() == row["days"]
        assert f.loc[valid, "episode_id"].nunique() == row["episodes"]
        for metric, vector in cached_scores[row["variant"]].items():
            values = vector[selected]
            result = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
            close(result, row[metric], "saved metric " + row["variant"] + " " + metric, 1e-12)

    metrics = pd.read_csv(study / "metrics.csv")
    for row in metrics.to_dict("records"):
        selected = (f.split.eq(row["split"]) & f.horizon.eq(row["horizon"]) & ~f.excluded_main).to_numpy()
        check_metric_row(row, selected)
    daily = pd.read_parquet(study / "daily.parquet")
    for row in daily.to_dict("records"):
        selected = (f.date.eq(row["date"]) & f.horizon.eq(row["horizon"]) & ~f.excluded_main).to_numpy()
        check_metric_row(row, selected)
    conditional = pd.read_csv(study / "conditional_metrics.csv")
    for row in conditional.to_dict("records"):
        fields = row["group_fields"].split(",")
        values = ast.literal_eval(row["group"])
        if not isinstance(values, tuple):
            values = (values,)
        selected = f.split.eq(row["split"]) & f.horizon.eq(cfg["primary_horizon"]) & ~f.excluded_main
        for field, value in zip(fields, values):
            selected &= f[field].eq(value)
        check_metric_row(row, selected.to_numpy())
    contrasts = read(study / "paired_day_contrasts.json")
    random = np.random.default_rng(cfg["model"]["seed"])
    for row in contrasts:
        a = daily[(daily.variant == row["variant"]) & (daily.split == "test") & (daily.horizon == row["horizon"])].set_index("date")
        b = daily[(daily.variant == row["baseline"]) & (daily.split == "test") & (daily.horizon == row["horizon"])].set_index("date")
        difference = (a[row["metric"]] - b[row["metric"]]).dropna().to_numpy()
        boot = difference[random.integers(0, len(difference), (999, len(difference)))].mean(1)
        assert row["days"] == len(difference)
        close(row["mean_difference"], difference.mean(), "paired day mean", 1e-12)
        close([row["interval_low"], row["interval_high"]], np.quantile(boot, [.025, .975]), "paired day interval", 1e-12)

    report = dict(status="PASS", source=str(source), study=str(study),
        study_manifest_sha256=digest(study / "manifest.json"), input_manifest_sha256=digest(source / "manifest.json"),
        verifier_sha256=digest(Path(__file__)), rows=len(f), training_rows=len(train),
        numerical_implementation_hashes_match=True, descriptive_implementation_drift=implementation_drift,
        training_cutoff_ns=cutoff, max_training_release_ns=int(train.release_ns.max()),
        transform_statistics_recomputed_from_training_only=True, exact_feature_whitelists_checked=True,
        model_reconstruction=reconstruction, frequency_control_recomputed=True, adaptations=adaptations,
        real_prefix=dict(cutoff_ns=prefix_cutoff, rows=int(prefix_mask.sum()), variant="geometry_recent2",
                         rebuilt_and_future_labels_and_predictions_perturbed=True),
        all_probability_rows_valid=True, metrics_rows=len(metrics), daily_metric_rows=len(daily),
        conditional_metric_rows=len(conditional), paired_day_contrasts=len(contrasts),
        prediction_numerics=numerical, cross_horizon_prediction_coherence=coherence,
        elapsed_seconds=time.perf_counter() - started,
        limitations=["This verifies saved numerical forecasts, not economic usefulness or future market stability",
                     "Cross-horizon prediction coherence is measured, not enforced by the model",
                     "Market payloads were verified by the separate input audit and not rehashed here"],
    )
    (study / "model_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="research_results/relative_episode_v1/input_v3")
    parser.add_argument("--study", default="research_results/relative_episode_v1/study_v4")
    args = parser.parse_args()
    report = verify(ROOT / args.input, ROOT / args.study)
    print(json.dumps({key: report[key] for key in ("status", "rows", "training_rows", "metrics_rows",
                     "daily_metric_rows", "conditional_metric_rows", "paired_day_contrasts", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
