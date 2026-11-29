"""Chronological forecast revision for competing POI outcomes at active landmarks.

The primary comparison is the fixed 16-step critic vs the observed-history
forecast at three minutes. Eight boosting steps and GRU epochs 2/4/8 are
capacity checks. No model is selected by the later-period score.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


OUT = Path("research_results/poi_selfcrit_90")
LABELS = ["CONTINUE", "RETURN", "TIMEOUT"]
PROBS = ["p_continue", "p_return", "p_neither"]
PRIOR = ["p0_continue", "p0_return", "p0_neither"]
SEED = 7961


def forecast_blocks(frame, warmup=20, step=20):
    """Forward folds with all alternatives/landmarks of a date kept together."""
    dates = np.sort(frame.loc[frame.split.eq("train"), "date"].unique())
    for k in range(warmup, len(dates), step):
        yield frame.date.isin(dates[:k]), frame.date.isin(dates[k:k + step])
    later = frame.split.ne("train")
    if later.any():
        yield frame.split.eq("train"), later


def boosting(x, y, iterations=16):
    if y.nunique() == 1:
        return DummyClassifier(strategy="prior").fit(x, y)
    model = HistGradientBoostingClassifier(
        max_iter=iterations, max_leaf_nodes=7, min_samples_leaf=25,
        learning_rate=.12, l2_regularization=2, max_bins=63,
        early_stopping=False, random_state=SEED,
    )
    return model.fit(x, y)


def probabilities(model, x):
    result = np.full((len(x), len(LABELS)), 1.e-6)
    result[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(x)
    result = np.clip(result, 1.e-6, 1.)
    return result / result.sum(axis=1, keepdims=True)


def forecast_bins(frame):
    return frame.p0_continue.mul(4).fillna(-1).clip(-1, 3).astype(int)


def expected_profile(reference, delta_cols):
    groups = reference.groupby(["lag_min", forecast_bins(reference)], observed=True)[delta_cols]
    lag = reference.groupby("lag_min", observed=True)[delta_cols].mean()
    return lag, groups.mean(), groups.count()


def response_residuals(profile, current, delta_cols):
    """Expected change among survivors at the same lag and similar initial belief.

    Local interval means shrink toward the pooled lag mean (20 observations).
    Fitting uses predictors alone from earlier dates. No later event, PnL or model
    action contributes to the expectation. A missing measurement stays missing.
    """
    broad, local, counts = profile
    lag_mean = broad.reindex(current.lag_min).to_numpy()
    keys = pd.MultiIndex.from_arrays([current.lag_min, forecast_bins(current)])
    local_mean = local.reindex(keys).to_numpy()
    count = counts.reindex(keys).fillna(0).to_numpy()
    fraction = count / (count + 20.)
    expected = np.where(count > 0, fraction * local_mean + (1 - fraction) * lag_mean, lag_mean)
    return pd.DataFrame(current[delta_cols].to_numpy() - expected, index=current.index,
                        columns=["surprise_" + col for col in delta_cols])


def clock_surprise(reference, current, delta_cols):
    return response_residuals(expected_profile(reference, delta_cols), current, delta_cols)


def predict_prefix(bundle, landmarks):
    """Apply the frozen research critic to current causal rows including the TP.

    Requires exactly one original TP per episode. Accepts feature-only records
    from build.snapshot and TP-relative deltas. No outcome or PnL is read.
    """
    if "origin_ns" in landmarks and (landmarks.origin_ns <= bundle["training_end_ns"]).any():
        raise ValueError("The frozen critic is for observations strictly after its training prefix")
    current = landmarks[unique_columns(["episode_id"], bundle["snapshot"], bundle["deltas"])].copy()
    current = current.replace([np.inf, -np.inf], np.nan)
    origin = current[current.lag_min == 0]
    if origin.episode_id.duplicated().any() or set(current.episode_id) != set(origin.episode_id):
        raise ValueError("Prefix requires one TP observation for each episode")
    p0 = probabilities(bundle["initial_estimator"], origin[bundle["snapshot"]])
    first = pd.DataFrame(p0, index=origin.episode_id, columns=PRIOR)
    current[PRIOR] = first.reindex(current.episode_id).to_numpy()
    surprises = response_residuals(bundle["profile"], current, bundle["deltas"])
    features = pd.concat([current, surprises], axis=1)
    probs = probabilities(bundle["estimator"], features[bundle["critic_features"]])
    result = pd.DataFrame(probs, index=landmarks.index, columns=PROBS)
    return pd.concat([result, current[PRIOR], surprises], axis=1)


def prepare_revision(frame, snapshot, deltas):
    """Original forecasts and expected checkpoint evidence are always out-of-date-sample."""
    additional = PRIOR + ["surprise_" + col for col in deltas]
    frame = pd.concat([frame, pd.DataFrame(np.nan, index=frame.index, columns=additional)], axis=1)
    first = frame.lag_min.eq(0)
    for tr, val in forecast_blocks(frame):
        base = tr & first & frame.y.ge(0)
        model = boosting(frame.loc[base, snapshot], frame.loc[base, "y"])
        origins = frame.loc[val & first]
        prob = pd.DataFrame(probabilities(model, origins[snapshot]), index=origins.episode_id, columns=PRIOR)
        frame.loc[val, PRIOR] = prob.reindex(frame.loc[val, "episode_id"]).to_numpy()
        history = frame.loc[tr]
        extra = clock_surprise(history, frame.loc[val], deltas)
        frame.loc[val, extra.columns] = extra
    return frame, model, expected_profile(history, deltas)


def sequence_arrays(frame, x):
    """Pad only to the right. indices are relative row offsets in frame."""
    orders = frame.reset_index(drop=True).sort_values(["episode_id", "lag_min"], kind="stable")
    groups = list(orders.groupby("episode_id", sort=False).indices.values())
    width = max(map(len, groups))
    idx = np.full((len(groups), width), -1, dtype=int)
    data = np.zeros((len(groups), width, x.shape[1]), dtype=np.float32)
    positions = orders.index.to_numpy()
    for i, group in enumerate(groups):
        chosen = positions[group]
        idx[i, :len(chosen)] = chosen
        data[i, :len(chosen)] = x[chosen]
    return data, idx


def fit_sequence(frame, tr, val, cols):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    start = time.perf_counter()
    active_classes = np.sort(frame.loc[tr & frame.y.ge(0), "y"].unique())
    ref = frame.loc[tr, cols]
    medians = ref.median().fillna(0.)
    scale = (ref.quantile(.75) - ref.quantile(.25)).replace(0, np.nan).fillna(1.)

    def encode(sub):
        z = sub[cols].sub(medians).div(scale).clip(-8, 8)
        x = np.column_stack([z.fillna(0).to_numpy(), z.isna().to_numpy()]).astype(np.float32)
        data, indices = sequence_arrays(sub, x)
        y = np.full(indices.shape, -100, dtype=np.int64)
        good = indices >= 0
        observed = sub.y.to_numpy()[indices[good]]
        y[good] = pd.Index(active_classes).get_indexer(observed)
        y[y < 0] = -100
        return torch.tensor(data), torch.tensor(y), indices

    x, y, _ = encode(frame.loc[tr])
    xv, _, iv = encode(frame.loc[val])
    hidden = 24
    enc = nn.GRU(x.shape[-1], hidden, batch_first=True)
    output = nn.Linear(hidden, len(active_classes))
    opt = torch.optim.AdamW([*enc.parameters(), *output.parameters()], lr=.002)
    rng = np.random.default_rng(SEED)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    preds = {}
    for epoch in range(1, 9):
        for batch in np.array_split(rng.permutation(len(x)), max(1, (len(x) + 63) // 64)):
            if not (y[batch] >= 0).any():
                continue
            opt.zero_grad()
            scores = output(enc(x[batch])[0])
            loss = loss_fn(scores.reshape(-1, len(active_classes)), y[batch].flatten())
            loss.backward()
            nn.utils.clip_grad_norm_([*enc.parameters(), *output.parameters()], 1.)
            opt.step()
        if epoch in (2, 4, 8):
            with torch.no_grad():
                probs = output(enc(xv)[0]).softmax(-1).numpy()
            arr = np.full((int(val.sum()), len(LABELS)), 1.e-6)
            arr[np.ix_(iv[iv >= 0], active_classes)] = probs[iv >= 0]
            arr /= arr.sum(axis=1, keepdims=True)
            preds[{2: "gru2", 4: "gru", 8: "gru8"}[epoch]] = arr
    return preds, time.perf_counter() - start


def unique_columns(*groups):
    return list(dict.fromkeys(col for group in groups for col in group))


def check_contract(frame, features):
    cols = unique_columns(*features.values())
    assert set(cols).issubset(frame.columns)
    assert all(c.startswith(("x_", "d_")) or c in {"lag_min", "side", "friction"} for c in cols), cols
    assert not frame.duplicated(["episode_id", "checkpoint_ns"]).any()
    assert (frame.groupby("episode_id").date.nunique() == 1).all()
    assert (frame.groupby("episode_id").lag_min.min() == 0).all()
    assert (frame.checkpoint_ns < frame.deadline_ns).all()
    assert (frame[cols].select_dtypes(exclude=["number", "bool"]).shape[1] == 0)
    assert set(frame.outcome.unique()).issubset([*LABELS, "UNKNOWN"])


def main():
    from .scores import evaluate

    started = time.perf_counter()
    source = OUT / "checkpoints.parquet"
    frame = pd.read_parquet(source).sort_values(["date", "episode_id", "lag_min"]).reset_index(drop=True)
    features = json.loads((OUT / "features.json").read_text(encoding="utf8"))
    check_contract(frame, features)
    frame["y"] = pd.Categorical(frame.outcome, categories=LABELS).codes.astype("int64")
    geometry = unique_columns(["lag_min"], features["geometry"])
    snapshot = unique_columns(geometry, features["friction"], features["memory"], features["market"])
    deltas = features["delta"]
    history = unique_columns(snapshot, deltas)
    frame[history] = frame[history].replace([np.inf, -np.inf], np.nan)
    frame, final_prior, final_profile = prepare_revision(frame, snapshot, deltas)
    surprise = ["surprise_" + c for c in deltas]
    arms = {"geometry": geometry, "clock": ["lag_min", *PRIOR], "snapshot": snapshot,
            "history": history, "critic": unique_columns(history, PRIOR, surprise)}
    # Descriptive ablations, frozen after the primary comparison. The complete
    # snapshot is their matched control. Geometry of B and C stays in every arm.
    arms["snapshot_without_visits"] = [c for c in snapshot if c not in features["memory"]]
    arms["snapshot_without_vwap"] = [c for c in snapshot if not c.startswith("x_vwap")]
    frame["boundary_now"] = np.select(
        [frame.x_dist_c <= 0, frame.x_dist_return <= 0], ["beyond_C", "beyond_B"], default="between")
    provenance = []
    all_forecasts = []
    inspect = ["episode_id", "date", "split", "selected", "checkpoint_ns", "lag_min",
               "friction", "outcome", "boundary_now", *PRIOR, *surprise]
    if "side" in frame:
        inspect.append("side")
    for tr, val in forecast_blocks(frame, warmup=40):
        train = tr & frame.p0_continue.notna()
        known = train & frame.y.ge(0)
        out = frame.loc[val, inspect].copy()
        assert out.p0_continue.notna().all()
        fold = {"last_training_date": str(frame.loc[train, "date"].max()),
                "first_forecast_date": str(out.date.min()), "n_train_known": int(known.sum()),
                "n_predict": len(out)}
        train_end = int(frame.loc[train, "deadline_ns"].max())
        assert train_end < frame.loc[val, "origin_ns"].min()
        fold["max_training_deadline_ns"] = train_end
        preds = {"frozen": out[PRIOR].to_numpy()}
        for arm, cols in arms.items():
            for it in ((8, 16) if arm in ("history", "critic") else (16,)):
                m = boosting(frame.loc[known, cols], frame.loc[known, "y"], it)
                preds[arm if it == 16 else arm + "8"] = probabilities(m, frame.loc[val, cols])
                if arm == "critic" and it == 16 and not frame.loc[val, "split"].eq("train").any():
                    bundle = dict(estimator=m, snapshot=snapshot, deltas=deltas, critic_features=cols,
                                  initial_estimator=final_prior, profile=final_profile,
                                  training_end_ns=train_end, class_order=LABELS)
                    joblib.dump(bundle, OUT / "frozen_critic.joblib", compress=3)
                    reproduced = predict_prefix(joblib.load(OUT / "frozen_critic.joblib"), frame.loc[val])
                    np.testing.assert_allclose(reproduced[PROBS], preds[arm], atol=1.e-14)
                    first_three = frame.loc[val & frame.lag_min.le(3)]
                    truncated = predict_prefix(bundle, first_three)
                    np.testing.assert_allclose(truncated, reproduced.loc[first_three.index], atol=1.e-14)
                    fold["reproduced_from_saved_model"] = len(reproduced)
                    fold["reproduced_with_truncated_prefix"] = len(truncated)
        recurrent, gru_secs = fit_sequence(frame, train, val, history)
        preds.update(recurrent)
        fold["gru_seconds"] = round(gru_secs, 3)
        provenance.append(fold)
        for arm, ps in preds.items():
            records = out.copy()
            records["model"] = arm
            records[PROBS] = ps
            all_forecasts.append(records)
    all_forecasts = pd.concat(all_forecasts, ignore_index=True)
    assert np.allclose(all_forecasts[PROBS].sum(axis=1), 1., atol=1.e-5)
    assert not all_forecasts.duplicated(["episode_id", "checkpoint_ns", "model"]).any()
    staged = OUT / "predictions.partial.parquet"
    all_forecasts.to_parquet(staged, index=False)
    staged.replace(OUT / "predictions.parquet")
    evaluate(all_forecasts, OUT)
    audit = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
             "label_order": LABELS, "primary": "critic vs history, 3-minute active landmark",
             "features": arms, "folds": provenance, "sequence": "GRU-24, strictly prefix, CPU, 2/4/8 epochs; 4 primary",
             "total_seconds": round(time.perf_counter() - started, 2)}
    (OUT / "model_contract.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print([(d["last_training_date"], d["n_predict"], d["gru_seconds"]) for d in provenance], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
