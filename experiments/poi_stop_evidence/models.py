"""Same-clock post-stop representation ablation and temporally calibrated action selection."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.poi_persistence.evaluate import LEARN_FEATURES, POSTSTOP_FEATURES
from experiments.poi_selfcrit_90.scores import day_interval


SOURCE = Path("research_results/poi_persistence")
OUT = Path("research_results/poi_stop_evidence")
KEY = ["episode_id", "date", "decision_ns"]
ARMS = ("prior", "previous", "clean_speed", "snapshot", "post", "combined")
TASKS = ("either", "direction", "same_r", "flip_r")
PARAMS = dict(max_iter=16, max_leaf_nodes=4, min_samples_leaf=28, l2_regularization=3.,
              learning_rate=.1, early_stopping=False, random_state=712)


def choose(same, flip, threshold):
    same, flip = np.asarray(same), np.asarray(flip)
    if not np.isfinite(same).all() or not np.isfinite(flip).all():
        raise ValueError("Missing action forecast")
    return np.where(np.maximum(same, flip) > threshold, np.where(same >= flip, 1, -1), 0)


def realized(choice, same, flip):
    choice = np.asarray(choice)
    if not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Unknown action")
    return np.where(choice == 0, 0., np.where(choice > 0, same, flip))


def fit_thresholds(same, flip, same_cash, flip_cash):
    common = np.isfinite(same_cash) & np.isfinite(flip_cash)
    if not common.any():
        raise ValueError("Missing paired calibration labels")
    candidates = []
    for cutoff in (0., .125, .25, np.inf):
        action = choose(same, flip, cutoff)[common]
        cash = realized(action, same_cash[common], flip_cash[common])
        candidates.append((round(float(cash.sum()), 8), -np.count_nonzero(action), cutoff))
    return dict(calibrated=max(candidates)[2], zero=0.,
                probe=float(np.quantile(np.maximum(same, flip), .8)))


def calibration_table(frame, cutoffs):
    rows = []
    paired = frame.same_cash.notna() & frame.flip_cash.notna()
    for arm in ARMS:
        for threshold in (0., .125, .25, np.inf):
            choice = choose(frame[arm + "_same_r"], frame[arm + "_flip_r"], threshold)
            cash = realized(choice, frame.same_cash, frame.flip_cash)
            rows.append(dict(model=arm, threshold=threshold, chosen=threshold == cutoffs[arm]["calibrated"],
                             n=len(frame), common=int(paired.sum()), proposed=int((choice != 0).sum()),
                             common_actions=int((choice[paired] != 0).sum()), unknown=int(np.isnan(cash).sum()),
                             common_cash=float(cash[paired].sum())))
    return pd.DataFrame(rows)


def load_data(post_fields):
    f = pd.read_parquet(SOURCE / "features_at_signal.parquet", filters=[("latency_ms", "==", 100)])
    new = pd.read_parquet(OUT / "features.parquet")
    assert not f.duplicated(KEY).any() and not new.duplicated(KEY).any()
    d = f.merge(new[KEY + list(post_fields)], on=KEY, how="outer", indicator=True, validate="1:1")
    assert d._merge.eq("both").all()
    d = d.drop(columns="_merge").sort_values(["date", "decision_ns"]).reset_index(drop=True)
    for side, rule in (("same", "signal_same_1"), ("flip", "signal_flip_1")):
        path = pd.read_parquet(SOURCE / "paths.parquet",
                               filters=[("latency_ms", "==", 100), ("rule", "==", rule)])
        value = path.loc[path.signal.isin(["reclaim", "acceptance"]), KEY + ["risk", "incremental_pnl"]]
        value = value.rename(columns={"risk": "path_risk", "incremental_pnl": side + "_cash"})
        d = d.merge(value, on=KEY, how="left", validate="1:1", indicator=True)
        assert d._merge.eq("both").all()
        np.testing.assert_allclose(d.risk, d.path_risk, rtol=0, atol=1e-12)
        d = d.drop(columns=["path_risk", "_merge"])
        d[side + "_r"] = d[side + "_cash"] / d.risk
    assert d.risk.gt(0).all()
    common = d[["same_r", "flip_r"]].notna().all(axis=1)
    winners = (d.same_cash > 1e-8).astype(int) + (d.flip_cash > 1e-8).astype(int)
    d["either"] = (winners > 0).where(common).astype(float)
    d["direction"] = d.same_cash.gt(1e-8).where(common & winners.eq(1)).astype(float)
    return d


def fit_heads(data, training, evaluation, families):
    pairs = data.same_r.notna() & data.flip_r.notna()
    fits = {}
    columns = KEY + ["signal", "risk", "same_cash", "flip_cash", *TASKS]
    frame = data.loc[evaluation, columns].copy()
    for arm, fields in families.items():
        for task in TASKS:
            case = training & pairs & data[task].notna()
            y = data.loc[case, task]
            if not len(y):
                raise ValueError("Empty training task: " + task)
            binary = task in ("either", "direction")
            if not fields or (binary and y.nunique() == 1):
                model = float(y.mean())
                pred = np.full(len(frame), model)
            else:
                estimator = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
                model = estimator(**PARAMS).fit(data.loc[case, fields], y)
                x = data.loc[evaluation, fields]
                pred = model.predict_proba(x)[:, 1] if binary else model.predict(x)
            frame[f"{arm}_{task}"] = pred
            fits[(arm, task)] = model
    return frame, fits


def make_choices(frame, cutoffs, archive, fold):
    keys = KEY + ["signal", "risk", "same_cash", "flip_cash"]
    records = []

    def store(name, actions, same, flip, threshold=np.nan):
        rows = frame[keys].copy()
        rows["fold"], rows["policy"], rows["choice"] = fold, name, np.asarray(actions, dtype=int)
        rows["score_same_r"], rows["score_flip_r"], rows["threshold"] = same, flip, threshold
        rows["selected_cash"] = realized(rows.choice, rows.same_cash, rows.flip_cash)
        records.append(rows)

    for name, sign in (("wait", 0), ("fixed_repeat", 1), ("fixed_flip", -1)):
        store(name, np.full(len(frame), sign), np.nan, np.nan)
    archival = frame[KEY].merge(archive, on=KEY, validate="1:1", how="left")
    assert archival.choice.notna().all()
    np.testing.assert_equal(choose(archival.score_same_r, archival.score_flip_r, 0.), archival.choice.to_numpy())
    store("archive", archival.choice, archival.score_same_r.to_numpy(), archival.score_flip_r.to_numpy(), 0.)
    for arm in ARMS:
        same, flip = frame[arm + "_same_r"].to_numpy(), frame[arm + "_flip_r"].to_numpy()
        for scheme, threshold in cutoffs[arm].items():
            name = arm if scheme == "calibrated" else arm + "_" + scheme
            store(name, choose(same, flip, threshold), same, flip, threshold)
    return pd.concat(records, ignore_index=True)


def periods(g):
    yield "late", g
    yield "atlas_8w", g[g.date.ge("2026-07-06") & g.date.lt("2026-08-31")]


def summaries(predictions, choices):
    scores, economics = [], []
    for period, eval_rows in periods(predictions):
        for state in ("all", "acceptance", "reclaim"):
            rows = eval_rows if state == "all" else eval_rows[eval_rows.signal.eq(state)]
            common = rows.same_r.notna() & rows.flip_r.notna()
            for task in TASKS:
                valid = rows.loc[common & rows[task].notna()]
                y = valid[task]
                if valid.empty:
                    continue
                binary = task in ("either", "direction")
                for arm in ARMS:
                    p = valid[f"{arm}_{task}"]
                    loss = (p - y) ** 2
                    previous = (valid[f"previous_{task}"] - y) ** 2
                    delta = loss - previous
                    prior_delta = loss - (valid[f"prior_{task}"] - y) ** 2
                    lo, hi = day_interval(delta, valid.date)
                    scores.append(dict(period=period, signal=state, task=task, model=arm,
                                       signals=len(rows), common=int(common.sum()), n=len(valid),
                                       days=valid.date.nunique(), target_mean=y.mean(), loss=loss.mean(),
                                       metric="Brier" if binary else "MSE_R2",
                                       auc=roc_auc_score(y, p) if binary and y.nunique() == 2 else np.nan,
                                       delta_prior=prior_delta.mean(), delta_previous=delta.mean(), lo=lo, hi=hi))
    for period, eval_rows in periods(choices):
        for state in ("all", "acceptance", "reclaim"):
            rows = eval_rows if state == "all" else eval_rows[eval_rows.signal.eq(state)]
            source = rows.set_index("episode_id")
            archived = source.loc[source.policy.eq("archive"), "selected_cash"]
            previous = source.loc[source.policy.eq("previous"), "selected_cash"]
            for policy, group in source.groupby("policy"):
                known = group.loc[group.same_cash.notna() & group.flip_cash.notna()]
                delta_archive = known.selected_cash - archived.loc[known.index]
                delta_previous = known.selected_cash - previous.loc[known.index]
                lo, hi = day_interval(known.selected_cash, known.date)
                alo, ahi = day_interval(delta_archive, known.date)
                plo, phi = day_interval(delta_previous, known.date)
                economics.append(dict(period=period, signal=state, policy=policy, signals=len(group),
                                      common=len(known), selected_unknown=group.selected_cash.isna().sum(),
                                      chosen_all=group.choice.ne(0).sum(), days=known.date.nunique(),
                                      repeats=known.choice.eq(1).sum(), flips=known.choice.eq(-1).sum(),
                                      cash=known.selected_cash.sum(), mean=known.selected_cash.mean(),
                                      lo=lo, hi=hi, delta_archive=delta_archive.sum(),
                                      mean_delta_archive=delta_archive.mean(), archive_lo=alo, archive_hi=ahi,
                                      delta_previous=delta_previous.sum(), mean_delta_previous=delta_previous.mean(),
                                      previous_lo=plo, previous_hi=phi))
    return pd.DataFrame(scores), pd.DataFrame(economics)


def main():
    from .features import FEATURE_COLUMNS
    fields = LEARN_FEATURES + POSTSTOP_FEATURES
    clean_speed = ["post_mid_move_r" if f == "speed_6s_r" else f for f in fields]
    snapshot = ["risk", "reclaimed", "seconds_to_signal", "wall_gap_r", "spread_now_r"]
    families = dict(prior=[], previous=fields, clean_speed=clean_speed, snapshot=snapshot,
                    post=list(FEATURE_COLUMNS), combined=fields + list(FEATURE_COLUMNS))
    data = load_data(FEATURE_COLUMNS)
    assert data.date.ge("2026-04-01").all() and data.date.le("2026-09-01").all()
    april = data.date.lt("2026-05-01")
    may = data.date.ge("2026-05-01") & data.date.lt("2026-06-01")
    cal, _ = fit_heads(data, april, may, families)
    cutoffs = {arm: fit_thresholds(cal[arm + "_same_r"].to_numpy(), cal[arm + "_flip_r"].to_numpy(),
                                   cal.same_cash.to_numpy(), cal.flip_cash.to_numpy()) for arm in ARMS}
    pd.DataFrame(cutoffs).T.rename_axis("model").to_csv(OUT / "thresholds.csv")
    calibration_table(cal, cutoffs).to_csv(OUT / "threshold_calibration.csv", index=False)
    test, fits = fit_heads(data, april | may, data.date.ge("2026-06-01"), families)
    archive = pd.read_parquet(SOURCE / "score_at_signal.parquet",
                              filters=[("rule", "==", "learned_1"), ("latency_ms", "==", 100)])
    out = []
    for frame, fold in ((cal, "cal"), (test, "test")):
        out.append(make_choices(frame, cutoffs, archive, fold))
        frame["fold"] = fold
    choices = pd.concat(out, ignore_index=True)
    assert not choices.duplicated(["policy", "episode_id"]).any()
    predictions = pd.concat([cal, test], ignore_index=True)
    predictions.to_parquet(OUT / "predictions.parquet", index=False)
    choices.to_parquet(OUT / "choices.parquet", index=False)
    scores, economics = summaries(test, choices[choices.fold.eq("test")])
    scores.to_csv(OUT / "model_scores.csv", index=False)
    economics.to_csv(OUT / "model_paired.csv", index=False)
    model_path = OUT / "models.joblib"
    joblib.dump(dict(families=families, fits=fits, cutoffs=cutoffs, params=PARAMS), model_path)
    saved = joblib.load(model_path)
    test_input = data.loc[data.date.ge("2026-06-01")]
    split_counts = []
    for (arm, task), model in saved["fits"].items():
        if isinstance(model, float):
            yhat = model
        else:
            x = test_input[saved["families"][arm]]
            yhat = model.predict_proba(x)[:, 1] if task in ("either", "direction") else model.predict(x)
            counts = np.zeros(x.shape[1], dtype=int)
            for trees in model._predictors:
                for tree in trees:
                    nodes = tree.nodes[tree.nodes["is_leaf"] == 0]
                    np.add.at(counts, nodes["feature_idx"].astype(int), 1)
            for name, count in zip(x.columns, counts):
                split_counts.append(dict(model=arm, task=task, feature=name, splits=count))
        np.testing.assert_allclose(test[f"{arm}_{task}"], yhat, atol=1e-12, rtol=0)
    pd.DataFrame(split_counts).to_csv(OUT / "model_splits.csv", index=False)
    coverage = []
    for name, subset in (("train_apr", data[april]), ("cal_may", data[may]), ("test", test),
                         ("atlas_8w", test[test.date.ge("2026-07-06") & test.date.lt("2026-08-31")])):
        for signal, rows in [("all", subset), *subset.groupby("signal")]:
            coverage.append(dict(split=name, signal=signal, n=len(rows), days=rows.date.nunique(),
                                 common=rows.either.notna().sum(), either_win=rows.either.eq(1).sum(),
                                 unique=rows.direction.notna().sum(), unknown_same=rows.same_cash.isna().sum(),
                                 unknown_flip=rows.flip_cash.isna().sum(), first=rows.date.min(), last=rows.date.max()))
    pd.DataFrame(coverage).to_csv(OUT / "coverage_models.csv", index=False)
    (OUT / "model_receipt.json").write_text(json.dumps(dict(families=families, training_last=data.loc[april | may, "date"].max(),
        predictions_reloaded=True, predictions_rows=len(predictions), choices_rows=len(choices),
        training_requires_both_actions_known=True, execution_latency_ms=100, commission=0.), indent=2), encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
