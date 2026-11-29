"""Delivery-time forecasts and realized-loss risk from a frozen pre-entry break score."""
import json
import numpy as np
import pandas as pd
from evaluate import auc
from ledger import HERE, RUN, NS, experimental_risks


TARGETS = ("seconds", "exit_by_60s", "exit_by_180s", "exit_by_300s",
           "cash_loss_any", "cash_loss_at_least_4")
SHRINKAGE = 30


def risk_forecasts():
    meta = pd.read_parquet(RUN / "data/meta.parquet")
    raw = pd.read_parquet(RUN / "data/break_calibrated.parquet").set_index("origin_id")
    scores = {"raw": meta.origin_id.map(raw.p).to_numpy(),
              "recent_calibration": meta.origin_id.map(raw.p_recent).to_numpy(),
              **experimental_risks(meta)}
    folds = json.loads((RUN / "data/folds.json").read_text())
    common = pd.read_parquet(HERE / "ledger.parquet", columns=["origin_id", "common"])
    admitted = meta.origin_id.isin(common.loc[common.common, "origin_id"]).to_numpy()
    known = meta.follow.notna().to_numpy()
    duration = (meta.exit_ns.to_numpy() - meta.entry_ns.to_numpy()) / NS
    branch = meta.exit_reason.eq("reverse").to_numpy()
    outcomes = np.column_stack([duration, duration <= 60, duration <= 180, duration <= 300,
                                meta.follow < 0, meta.follow <= -4]).astype("float64")
    outcomes[~known] = np.nan
    assert np.nanmin(outcomes[:, 0]) >= 0 and np.nanmax(outcomes[:, 0]) <= 901
    row = np.arange(len(meta))
    mechanic = meta.groupby(["scale", "family", "side"]).ngroup().to_numpy()
    session = meta.session_bucket.to_numpy()
    outputs = []
    for fold in folds:
        previous = (row < fold["train_stop"]) & known
        test = (row >= fold["test_start_idx"]) & (row < fold["test_stop"]) & admitted
        assert meta.loc[previous, "label_available_ns"].max() < meta.loc[test, "signal_ns"].min()
        for kind in np.unique(mechanic[test]):
            mechanic_past = previous & (mechanic == kind)
            stratum = test & (mechanic == kind)
            prior = branch[mechanic_past].mean()
            branch_means = []
            for value in [False, True]:
                source = mechanic_past & (branch == value)
                if not source.any():
                    source = previous & (branch == value)
                branch_means.append(outcomes[source].mean(axis=0))
            for bucket in np.unique(session[stratum]):
                past = mechanic_past & (session == bucket)
                selected = stratum & (session == bucket)
                rate = (branch[past].sum() + SHRINKAGE * prior) / (past.sum() + SHRINKAGE)
                conditional = []
                for value, parent_mean in zip([False, True], branch_means):
                    subset = past & (branch == value)
                    sums = outcomes[subset].sum(axis=0)
                    conditional.append((sums + SHRINKAGE * parent_mean) / (subset.sum() + SHRINKAGE))
                count = selected.sum()
                batch = {"mechanic_session": np.full(count, rate),
                         "true_future": np.where(known[selected], branch[selected], np.nan),
                         **{name: values[selected] for name, values in scores.items()}}
                for name, prob in batch.items():
                    if name != "true_future":
                        assert np.isfinite(prob).all()
                    predicted = conditional[0] + prob[:, None] * (conditional[1] - conditional[0])
                    frame = pd.DataFrame(predicted, columns=["pred_" + key for key in TARGETS])
                    frame[list(TARGETS)] = outcomes[selected]
                    frame["risk_source"] = name
                    frame["origin_id"] = meta.loc[selected, "origin_id"].to_numpy()
                    frame["week"] = fold["test_start"]
                    outputs.append(frame)
    return pd.concat(outputs, ignore_index=True)


def bootstrap_mean_difference(weekly):
    """Paired 4-week circular blocks with each replicate's own known count."""
    values = weekly[["loss_difference", "known"]].to_numpy()
    rng = np.random.default_rng(20261124)
    starts = rng.integers(len(values), size=(3000, (len(values) + 3) // 4))
    indices = (starts[:, :, None] + np.arange(4)[None, None, :]) % len(values)
    sampled = values[indices.reshape(len(starts), -1)[:, :len(values)]].sum(axis=1)
    return np.quantile(sampled[:, 0] / sampled[:, 1], [.025, .975])


def summarize(predictions, control="mechanic_session", output="risk_use"):
    prior = predictions[predictions.risk_source.eq(control)].set_index("origin_id")
    rows = []
    weeks = []
    for name, frame in predictions.groupby("risk_source"):
        assert len(frame) == 21391 and frame.origin_id.is_unique
        for target in TARGETS:
            known = frame.loc[frame[target].notna()].copy()
            assert len(known) == 20974
            y = known[target].to_numpy()
            forecast = known["pred_" + target].to_numpy()
            benchmark = prior.loc[known.origin_id, "pred_" + target].to_numpy()
            loss = np.abs(forecast-y) if target == "seconds" else np.square(forecast-y)
            base_loss = np.abs(benchmark-y) if target == "seconds" else np.square(benchmark-y)
            known["abs_or_brier"] = loss
            known["loss_difference"] = loss - base_loss
            weekly = known.groupby("week").agg(known=(target, "size"), total=("abs_or_brier", "sum"),
                                               loss_difference=("loss_difference", "sum"))
            lo, hi = bootstrap_mean_difference(weekly)
            rows.append(dict(risk_source=name, target=target, known=len(y), mean_outcome=y.mean(),
                             mean_prediction=forecast.mean(), loss=loss.mean(), control_loss=base_loss.mean(),
                             delta_loss=(loss-base_loss).mean(), delta_lo=lo, delta_hi=hi,
                             auc=auc(y, forecast) if target != "seconds" else np.nan,
                             rmse=float(np.sqrt(np.mean((forecast-y)**2))) if target == "seconds" else np.nan,
                             improved_weeks=int((weekly.loss_difference < -1e-12).sum())))
            weekly["risk_source"] = name
            weekly["target"] = target
            weeks.append(weekly.reset_index())
    pd.DataFrame(rows).to_csv(HERE / (output+".csv"), index=False)
    pd.concat(weeks, ignore_index=True).to_csv(HERE / (output+"_weeks.csv"), index=False)


if __name__ == "__main__":
    forecasts = risk_forecasts()
    summarize(forecasts)
    print("sources", forecasts.risk_source.nunique(), "slots per source", forecasts.origin_id.nunique())
