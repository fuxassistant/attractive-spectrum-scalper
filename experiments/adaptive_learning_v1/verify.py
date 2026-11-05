"""Independent saved-artifact audit; no SessionHistory or runner helpers used."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from experiments.mechanical_lab.data import ROOT


EVENTS = ("NONE", "DEEP", "EXTEND")
STATES = [("NONE", -1, 0, 0)] + [
    (event, t, d, u) for event in EVENTS[1:] for t in range(3)
    for d in range(4) for u in range(4)
    if (event == "DEEP" and d >= 1) or (event == "EXTEND" and u >= 1)
]
EVENT_TIME = [("NONE", -1)] + [(e, t) for e in EVENTS[1:] for t in range(3)]
EI = np.array([EVENTS.index(s[0]) for s in STATES])
TI = np.array([EVENT_TIME.index(s[:2]) for s in STATES])
DI = np.array([s[2] for s in STATES])
UI = np.array([s[3] for s in STATES])
STRATA = [("local", "DRIVE"), ("local", "COUNTER"), ("broad", "DRIVE"), ("broad", "COUNTER")]
BASIS = np.array([[float(e == kind and t == at) for kind in EVENTS[1:] for at in range(3)]
                  + [float(d >= k) for k in (1, 2, 3)] + [float(u >= k) for k in (1, 2, 3)]
                  for e, t, d, u in STATES])
NS = 1_000_000_000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def same(actual, expected, context, atol=2e-11):
    if isinstance(expected, (float, int, np.number)):
        if not np.isclose(actual, expected, rtol=atol, atol=atol, equal_nan=True):
            raise AssertionError(f"{context}: {actual!r} != {expected!r}")
    elif actual != expected and not (pd.isna(actual) and expected is None):
        raise AssertionError(f"{context}: {actual!r} != {expected!r}")


def scores(p, y):
    """Independent marginal sums and the original fixed proper data score."""
    p = np.asarray(p)
    rows = np.arange(len(y))
    e = np.column_stack([p[:, EI == k].sum(1) for k in range(3)])
    t = np.column_stack([p[:, TI == k].sum(1) for k in range(7)])
    d = np.column_stack([p[:, DI <= k].sum(1) for k in range(3)])
    u = np.column_stack([p[:, UI <= k].sum(1) for k in range(3)])
    joint = -np.log(np.maximum(1e-15, p[rows, y]))
    transition = -np.log(np.maximum(1e-15, t[rows, TI[y]]))
    depth = ((d - (DI[y, None] <= np.arange(3))) ** 2).mean(1)
    extension = ((u - (UI[y, None] <= np.arange(3))) ** 2).mean(1)
    conditional = e[:, 1:] / np.maximum(1e-15, e[:, 1:].sum(1, keepdims=True))
    seen = EI[y] != 0
    closs = np.full(len(y), np.nan)
    accuracy = closs.copy()
    closs[seen] = -np.log(np.maximum(1e-15, conditional[rows[seen], EI[y[seen]] - 1]))
    accuracy[seen] = np.argmax(conditional[seen], axis=1) + 1 == EI[y[seen]]
    return dict(joint_nll=joint, transition_nll=transition, depth_rps=depth,
                extension_rps=extension, structured_loss=.25 * joint + transition + .5 * depth + .5 * extension,
                event_nll=-np.log(np.maximum(1e-15, e[rows, EI[y]])),
                conditional_transition_nll=closs, conditional_transition_accuracy=accuracy,
                none_brier=(e[:, 0] - (EI[y] == 0)) ** 2)


class IndependentHistory:
    """Rebuild membership from issue records, without importing memory.py."""
    def __init__(self, f):
        self.f = f
        self.days = {}
        for day, g in f.groupby("ordinary_session_date"):
            self.days[day] = (g.symbol.iloc[0], bool(g.excluded_main.iloc[0]))
        seen, first = set(), []
        for i in sorted(range(len(f)), key=lambda j: (int(f.t_ns.iloc[j]), f.origin_id.iloc[j])):
            ep = f.episode_id.iloc[i]
            if ep not in seen:
                first.append(i)
                seen.add(ep)
        self.first = np.asarray(first)

    def get(self, clock, day, window):
        f = self.f
        before = sorted(d for d in self.days if d < day)
        candidate = before[-1] if before else None
        expected = date.fromisoformat(day) - timedelta(days=1)
        while expected.weekday() >= 5:
            expected -= timedelta(days=1)
        expected = expected.isoformat()
        reason = "NONE"
        if self.days[day][1]:
            reason = "EXCLUDED_CURRENT_DAY"
        elif expected not in self.days:
            reason = "FIRST_OBSERVED_DAY" if candidate is None else "MISSING_PREVIOUS_WEEKDAY"
        elif self.days[expected][1]:
            reason = "EXCLUDED_PREVIOUS_DAY"
        elif self.days[expected][0] != self.days[day][0]:
            reason = "CONTRACT_CHANGE"
        previous_day = expected if reason == "NONE" else None
        first = f.iloc[self.first]
        ok = first.known & ~first.excluded_main & first.split.isin(["validation", "test"])
        ok &= first.release_ns.lt(clock)
        curr = first.index[ok & first.ordinary_session_date.eq(day)].to_numpy(int)
        prev = first.index[ok & first.ordinary_session_date.eq(previous_day)].to_numpy(int)
        ap, ac = len(prev), len(curr)
        wp = max(0., 1. - ac / 128.) if window == "handover" else 1.
        if window == "current":
            prev, wp = np.array([], dtype=int), 0.
        if window == "previous":
            curr = np.array([], dtype=int)
        np_, nc = len(prev), len(curr)
        js = np.r_[prev, curr]
        w = np.r_[np.repeat(wp, np_), np.ones(nc)]
        js, w = js[w > 0], w[w > 0]
        total = float(w.sum())
        ess = total ** 2 / float(np.sum(w ** 2)) if total else 0.
        metadata = dict(n_previous=np_, n_current=nc, available_n_previous=ap, available_n_current=ac,
                        weighted_n_previous=np_ * wp, weighted_n_current=float(nc),
                        previous_day=previous_day, previous_candidate_day=candidate, reset_reason=reason,
                        max_feedback_ns=int(f.release_ns.iloc[js].max()) if len(js) else -1,
                        weight_sum=total, effective_n=ess, previous_weight=wp)
        return js, w, metadata


def features(f, spec):
    raw = f[spec["columns"]].to_numpy(float)
    missing = ~np.isfinite(raw)
    median, std = np.array(spec["median"]), np.array(spec["std"])
    z = np.tanh((np.where(missing, median, raw) - median) / (2 * std))
    strata = np.column_stack([(f.scale.eq(s) & f.phase.eq(p)).to_numpy(float) for s, p in STRATA])
    return np.c_[strata, z, missing.astype(float)]


def independent_shuffle(x, f, seed):
    result = x.copy()
    rng = np.random.default_rng(seed)
    groups = {}
    for i, r in enumerate(f.itertuples()):
        groups.setdefault((r.ordinary_session_date, r.scale, r.phase), []).append(i)
    for key in sorted(groups):
        ix = np.array(groups[key], dtype=int)
        result[ix, 4:] = x[rng.permutation(ix), 4:]
    return result


def verify(directory):
    manifest, protocol = read(directory / "manifest.json"), read(directory / "protocol.json")
    cfg = protocol["config"]
    checked_hashes = {}
    for name, expected in manifest["artifacts"].items():
        actual = sha(directory / name)
        assert actual == expected, f"Artifact hash mismatch: {name}"
        checked_hashes[name] = actual
    for name, expected in manifest["implementation"].items():
        assert sha(ROOT / name) == expected, f"Implementation changed after run: {name}"
    source = Path(protocol["source"])
    source_manifest = read(source / "manifest.json")
    assert sha(source / "manifest.json") == protocol["source_manifest_sha256"] == manifest["source_manifest_sha256"]
    for name in ("observations.parquet", "predictions.npz"):
        assert sha(source / name) == source_manifest["artifacts"][name]
    original = pd.read_parquet(source / "observations.parquet")
    take = original.horizon.eq(300).to_numpy()
    f = pd.read_parquet(directory / "observations.parquet")
    pd.testing.assert_frame_equal(f, original.loc[take].reset_index(drop=True), check_exact=True)
    assert f.origin_id.is_unique and f.horizon.eq(300).all() and cfg["horizon"] == 300
    for column in ("t_ns", "release_ns"):
        assert f[column].dtype == np.dtype("int64")
    assert (f.release_ns - f.t_ns).eq(300 * NS).all()
    with np.load(source / "predictions.npz") as z:
        base = z[cfg["base"]][take]
        experts = np.stack([z[e][take] for e in cfg["experts"]], axis=1)
    pool = experts.mean(1)
    with np.load(directory / "predictions.npz") as z:
        predictions = {k: z[k] for k in z.files}
    with np.load(directory / "coefficients.npz") as z:
        coefficients = {k: z[k] for k in z.files}
    np.testing.assert_array_equal(predictions["frozen_path"], base)
    np.testing.assert_array_equal(predictions["frozen_pool"], pool)
    for name, p in predictions.items():
        assert p.shape == (len(f), 73) and np.isfinite(p).all() and (p > 0).all(), name
        np.testing.assert_allclose(p.sum(1), 1., atol=2e-14, rtol=0)

    spec = read(directory / "features.json")
    train = f.loc[f.split.eq("train") & f.known & ~f.excluded_main]
    raw = train[spec["columns"]].to_numpy(float)
    med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in raw.T])
    std = np.where(np.isfinite(raw), raw, med).std(0)
    std[std < 1e-8] = 1.
    np.testing.assert_array_equal(med, spec["median"])
    np.testing.assert_array_equal(std, spec["std"])
    assert len(train) == protocol["training_rows"]
    X = features(f, spec)
    y = f.state_index.to_numpy(int)
    known = f.known.to_numpy(bool)
    expert_score = np.zeros((len(f), len(cfg["experts"])))
    for j in range(experts.shape[1]):
        expert_score[known, j] = scores(experts[known, j], y[known])["structured_loss"]
    updates = pd.read_parquet(directory / "updates.parquet")
    receipts = pd.read_parquet(directory / "receipts.parquet")
    assert updates.snapshot_id.is_unique
    assert not receipts.duplicated(["variant", "origin_id"]).any()
    receipt_groups = receipts.groupby("snapshot_id", sort=False).indices
    query_ids = f.loc[f.split.ne("train") & ~f.excluded_main, "origin_id"]
    for variant, g in receipts.groupby("variant"):
        assert sorted(g.origin_id) == sorted(query_ids), f"Missing/extra forecasts: {variant}"
    lookup = {origin: i for i, origin in enumerate(f.origin_id)}
    histories = IndependentHistory(f)
    max_prediction_error, max_mixture_error = 0., 0.
    snapshots_checked, fitted_checked, query_checked = 0, 0, 0
    own_episode_fallbacks, stratum_fallbacks = 0, 0
    all_history = {}
    for u in updates.itertuples(index=False):
        if u.variant.endswith("_shuffled"):
            window, kind = "both", "shuffled"
        else:
            kind, window = u.variant.split("_", 1)
        js, w, metadata = histories.get(int(u.snapshot_ns), u.market_day, window)
        all_history[u.snapshot_id] = (js, w)
        for key, value in metadata.items():
            same(getattr(u, key), value, f"{u.snapshot_id}/{key}")
        assert len(js) == u.fit_rows
        assert f.episode_id.iloc[js].is_unique
        assert not len(js) or (f.release_ns.iloc[js].lt(u.snapshot_ns).all() and f.t_ns.iloc[js].lt(u.snapshot_ns).all())
        counts, mass, ess = {}, {}, {}
        for s, phase in STRATA:
            key = f"{s}/{phase}"
            selected = (f.scale.iloc[js].eq(s) & f.phase.iloc[js].eq(phase)).to_numpy()
            sw = w[selected]
            counts[key] = int(selected.sum())
            mass[key] = float(sw.sum())
            ess[key] = float(sw.sum() ** 2 / (sw @ sw)) if len(sw) else 0.
        for column, expected in (("stratum_counts", counts), ("stratum_weight", mass), ("stratum_ess", ess)):
            saved = json.loads(getattr(u, column))
            for key, value in expected.items():
                same(saved[key], value, f"{u.snapshot_id}/{column}/{key}")
        can_fit = metadata["weight_sum"] >= cfg["minimum_weight"] and metadata["effective_n"] >= cfg["minimum_effective_n"]
        if not can_fit:
            assert u.status == "INSUFFICIENT_SUPPORT"
        else:
            assert u.status in ("FITTED", "OPTIMIZER_REJECTED")
        mix = np.repeat(1 / len(cfg["experts"]), len(cfg["experts"]))
        if can_fit and kind == "mix":
            means = np.average(expert_score[js], weights=w, axis=0)
            n_eff = float(w.sum() ** 2 / (w @ w))
            rho = min(.75, n_eff / (n_eff + cfg["prior_mass"]))
            logits = -.1 * min(n_eff, cfg["prior_mass"]) * (means - means.mean())
            mix = (1 - rho) / len(mix) + rho * softmax(logits)
        saved_mix = np.array([getattr(u, "w_" + expert) for expert in cfg["experts"]])
        max_mixture_error = max(max_mixture_error, float(np.max(np.abs(saved_mix - mix))))
        np.testing.assert_allclose(saved_mix, mix, atol=2e-14, rtol=0)
        if can_fit and kind != "mix":
            theta = coefficients[u.snapshot_id]
            assert theta.shape == (4 if kind == "cal" else X.shape[1], 12)
            same(u.theta_norm, np.linalg.norm(theta), "theta norm")
            assert bool(u.fit_converged) == (u.status == "FITTED")
            hist_x = X[js, :4] if kind == "cal" else X[js]
            if kind == "shuffled":
                salt = int.from_bytes(hashlib.sha256(f'{cfg["seed"]}:{u.market_day}:{u.snapshot_ns}'.encode()).digest()[:8], "little")
                hist_x = independent_shuffle(hist_x, f.iloc[js], salt)
            hp = softmax(np.log(base[js]) + hist_x @ theta @ BASIS.T, axis=1)
            data_loss = float(np.average(scores(hp, y[js])["structured_loss"], weights=w))
            penalty = cfg["prior_mass"] / (2 * w.sum()) * float((theta ** 2).sum())
            same(u.fit_final_data_loss, data_loss, "fitted data score")
            same(u.fit_penalty, penalty, "fitted penalty")
            same(u.fit_final_objective, data_loss + penalty, "fitted objective")
            same(u.fit_initial_objective, np.average(scores(base[js], y[js])["structured_loss"], weights=w), "initial data score")
            fitted_checked += 1

        r = receipts.iloc[receipt_groups[u.snapshot_id]]
        q = np.array([lookup[o] for o in r.origin_id])
        assert (r.snapshot_ns == u.snapshot_ns).all() and (r.market_day == u.market_day).all()
        assert f.t_ns.iloc[q].ge(u.snapshot_ns).all()
        hour = (u.snapshot_ns - int(pd.Timestamp(u.market_day, tz="UTC").value)) // (3600 * NS)
        at = cfg["update_hours_utc"].index(hour)
        end_hour = cfg["update_hours_utc"][at + 1] if at + 1 < len(cfg["update_hours_utc"]) else 24
        end = int(pd.Timestamp(u.market_day, tz="UTC").value) + end_hour * 3600 * NS
        expected_queries = f.index[f.ordinary_session_date.eq(u.market_day) & f.split.ne("train") & ~f.excluded_main
                                   & f.t_ns.ge(u.snapshot_ns) & f.t_ns.lt(end)].to_numpy()
        np.testing.assert_array_equal(q, expected_queries)
        episodes = set(f.episode_id.iloc[js])
        keys = [f"{f.scale.iloc[i]}/{f.phase.iloc[i]}" for i in q]
        own = np.array([f.episode_id.iloc[i] in episodes for i in q])
        enough_stratum = np.array([mass[k] >= cfg["minimum_query_stratum_episodes"] and ess[k] >= cfg["minimum_query_stratum_episodes"] for k in keys])
        admitted = (u.status == "FITTED") & ~own & enough_stratum
        np.testing.assert_array_equal(r.adapted.to_numpy(), admitted)
        reasons = np.where(admitted, "", u.status if u.status != "FITTED" else
                           np.where(own, "QUERY_EPISODE_IN_HISTORY", "STRATUM_SUPPORT"))
        np.testing.assert_array_equal(r.fallback_reason, reasons)
        for col in ("n_previous", "n_current", "weight_sum", "effective_n", "max_feedback_ns"):
            np.testing.assert_allclose(r[col].to_numpy(), metadata[col], rtol=0, atol=1e-12)
        for col, values in (("stratum_episodes", counts), ("stratum_weight", mass), ("stratum_effective_n", ess)):
            np.testing.assert_allclose(r[col].to_numpy(), [values[k] for k in keys], rtol=0, atol=1e-12)
        expected_p = (pool if kind == "mix" else base)[q].copy()
        if admitted.any():
            qs = q[admitted]
            if kind == "mix":
                expected_p[admitted] = sum(experts[qs, j] * mix[j] for j in range(len(mix)))
            else:
                xx = X[qs, :4] if kind == "cal" else X[qs]
                expected_p[admitted] = softmax(np.log(base[qs]) + xx @ coefficients[u.snapshot_id] @ BASIS.T, axis=1)
        saved_p = predictions[u.variant][q]
        max_prediction_error = max(max_prediction_error, float(np.max(np.abs(saved_p - expected_p))))
        np.testing.assert_allclose(saved_p, expected_p, atol=5e-13, rtol=0)
        prior = (pool if kind == "mix" else base)[q]
        np.testing.assert_allclose(r.l1_change, np.abs(expected_p - prior).sum(1), atol=5e-13, rtol=0)
        for j, event in enumerate(("none", "deep", "extend")):
            np.testing.assert_allclose(r["base_" + event], prior[:, EI == j].sum(1), atol=5e-13, rtol=0)
            np.testing.assert_allclose(r["new_" + event], expected_p[:, EI == j].sum(1), atol=5e-13, rtol=0)
        own_episode_fallbacks += int((reasons == "QUERY_EPISODE_IN_HISTORY").sum())
        stratum_fallbacks += int((reasons == "STRATUM_SUPPORT").sum())
        query_checked += len(q)
        snapshots_checked += 1

    untouched = f.split.eq("train") | f.excluded_main
    for variant in receipts.variant.unique():
        expected = pool if variant.startswith("mix_") else base
        np.testing.assert_array_equal(predictions[variant][untouched], expected[untouched])
    metric_checks, max_metric_error = 0, 0.
    for table in (pd.read_csv(directory / "metrics.csv"), pd.read_parquet(directory / "daily.parquet")):
        for row in table.itertuples(index=False):
            choose = f.split.eq(row.split) & ~f.excluded_main
            if hasattr(row, "date"):
                choose &= f.date.eq(row.date)
            observed = choose & f.known
            for field, value in dict(n=int(observed.sum()), unknown=int((choose & ~f.known).sum()),
                                     days=f.loc[observed].date.nunique(), episodes=f.loc[observed].episode_id.nunique()).items():
                same(getattr(row, field), value, field)
            independent_scores = scores(predictions[row.variant][observed], y[observed])
            for metric, values in independent_scores.items():
                mean = float(np.nanmean(values))
                actual = float(getattr(row, metric))
                max_metric_error = max(max_metric_error, abs(mean - actual))
                same(actual, mean, f"metric/{row.variant}/{metric}")
                metric_checks += 1

    # Six zero-initialized refits with independently selected history and a
    # future-poisoned frame. This tests real-prefix availability and saved theta;
    # the optimizer is reused, not claimed to be independently reimplemented.
    from .learner import SemanticTilt
    refits = []
    chosen_variants = ("cal_previous", "cal_current", "conditional_previous", "conditional_both",
                       "conditional_handover", "conditional_both_shuffled")
    for variant in chosen_variants:
        choices = updates.loc[updates.variant.eq(variant) & updates.status.eq("FITTED")
                              & updates.market_day.ge("2026-08-04")
                              & (updates.snapshot_ns.mod(86400 * NS) >= 9 * 3600 * NS)]
        u = choices.iloc[len(choices) // 2]
        clock = int(u.snapshot_ns)
        poison = f.copy()
        future = poison.release_ns.ge(clock)
        poison.loc[future, "state_index"] = 72 - np.maximum(0, poison.loc[future, "state_index"])
        poison.loc[future, "known"] = ~poison.loc[future, "known"]
        poison.loc[future, spec["columns"]] = 1e12
        window = "both" if variant.endswith("shuffled") else variant.split("_", 1)[1]
        js, w, _ = IndependentHistory(poison).get(clock, u.market_day, window)
        saved_js, saved_w = all_history[u.snapshot_id]
        np.testing.assert_array_equal(js, saved_js)
        np.testing.assert_array_equal(w, saved_w)
        prefix = f.loc[f.t_ns.lt(clock)].copy()
        assert prefix.index.equals(pd.RangeIndex(len(prefix))), "Source must be time ordered"
        prefix_js, prefix_w, _ = IndependentHistory(prefix).get(clock, u.market_day, window)
        np.testing.assert_array_equal(prefix_js, saved_js)
        np.testing.assert_array_equal(prefix_w, saved_w)
        xx = features(poison, spec)[js]
        if variant.startswith("cal_"):
            xx = xx[:, :4]
        if variant.endswith("shuffled"):
            salt = int.from_bytes(hashlib.sha256(f'{cfg["seed"]}:{u.market_day}:{clock}'.encode()).digest()[:8], "little")
            xx = independent_shuffle(xx, poison.iloc[js], salt)
        model = SemanticTilt().fit(base[js], xx, poison.state_index.to_numpy(int)[js], w,
                                   prior_mass=cfg["prior_mass"], max_iter=cfg["max_iter"])
        delta = float(np.max(np.abs(model.theta_ - coefficients[u.snapshot_id])))
        np.testing.assert_allclose(model.theta_, coefficients[u.snapshot_id], atol=1e-10, rtol=0)
        assert model.fit_receipt_["converged"]
        refits.append(dict(snapshot_id=u.snapshot_id, history_rows=len(js), poisoned_rows=int(future.sum()),
                           prefix_rows=len(prefix), real_truncated_prefix_matches=True,
                           max_theta_error=delta, independent_history=True, optimizer_reused=True))

    result = dict(status="PASS", source_target_unchanged=True, horizon=300, rows=len(f),
                  artifact_hashes_checked=checked_hashes, implementation_hashes_checked=manifest["implementation"],
                  source_manifest_sha256=sha(source / "manifest.json"), verifier_sha256=sha(Path(__file__)),
                  training_only_feature_statistics_verified=True, training_rows=len(train),
                  independent_state_catalog_size=len(STATES), snapshots_verified=snapshots_checked,
                  coefficient_objectives_verified=fitted_checked, forecast_receipts_verified=query_checked,
                  first_issued_episode_and_window_membership_verified=True,
                  strict_feedback_and_snapshot_order_verified=True, weighted_stratum_mass_and_ess_verified=True,
                  own_episode_fallbacks_verified=own_episode_fallbacks, stratum_fallbacks_verified=stratum_fallbacks,
                  max_prediction_reconstruction_error=max_prediction_error,
                  max_mixture_weight_error=max_mixture_error, metric_values_recomputed=metric_checks,
                  max_metric_error=max_metric_error, future_poison_refits=refits,
                  limitations=["Previously researched archive; no new blind evidence.",
                               "Bounded additive semantic correction, not an unrestricted learned mechanism.",
                               "Real-prefix refits reuse the learner optimizer; membership, features, marginals and reconstruction are independent.",
                               "Venue-day continuity uses weekdays and recorded exclusions, not a complete holiday calendar."])
    path = directory / "verification.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="research_results/adaptive_learning_v1/study_v1")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = verify(ROOT / args.study)
    print(json.dumps({k: v for k, v in result.items() if k not in (
        "artifact_hashes_checked", "implementation_hashes_checked", "future_poison_refits")}, indent=2))


if __name__ == "__main__":
    main()
