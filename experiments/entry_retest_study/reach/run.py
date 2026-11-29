"""Post-study diagnostic: predict the first return to entry at the earlier pullback."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.entry_retest_study.policy import DATA, HGB, SEED, WEEKS

OUT = DATA / "reach"
MIN_TRAIN = 50
MODELS = ("prior", "logistic", "hgb")
BLOCK_WEEKS = 11


def targets(paths):
    rows = paths.loc[paths.decision_ns.ge(0)].copy()
    event = rows.retest_ns.ge(0)
    negative = rows.status.eq("no_retest") & rows.exit_base.ge(0)
    unknown = rows.status.eq("support_before_retest_or_exit")
    assert (event.astype(int) + negative.astype(int) + unknown.astype(int)).eq(1).all()
    assert event.equals(rows.status.isin(["paired", "hold_unknown"]))
    assert rows.loc[event, "retest_ns"].gt(rows.loc[event, "decision_ns"]).all()
    assert rows.loc[negative, "exit_base"].gt(rows.loc[negative, "decision_ns"]).all()
    rows["returned"] = event.astype("Int8").mask(unknown)
    rows["mature_ns"] = np.where(event, rows.retest_ns, np.where(negative, rows.exit_base, -1))
    assert rows.origin_id.is_unique and rows.mature_ns.ge(0).equals(rows.returned.notna())
    return rows


def predict(paths, rows, features):
    clocks = paths.groupby("fold_id").signal_ns.min()
    assert clocks.index.tolist() == list(range(WEEKS))
    rows = rows.copy()
    rows[list(MODELS)] = np.nan
    training = []
    for week, cutoff in clocks.items():
        current = rows.fold_id.eq(week)
        mature = (rows.fold_id.lt(week) & rows.mature_ns.ge(0) & rows.mature_ns.lt(cutoff))
        train = rows.loc[mature]
        y = train.returned.to_numpy(dtype=int)
        training.append(dict(fold_id=week, cutoff_ns=int(cutoff), train=len(train),
                             train_returns=int(y.sum()), test=int(current.sum()),
                             max_train_maturity_ns=int(train.mature_ns.max()) if len(train) else -1,
                             last_train_fold=int(train.fold_id.max()) if len(train) else -1))
        if len(train) < MIN_TRAIN or not current.any():
            continue
        test = rows.loc[current, features]
        rows.loc[current, "prior"] = y.mean()
        if len(np.unique(y)) == 1:
            rows.loc[current, ["logistic", "hgb"]] = y[0]
            continue
        logistic = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
                                 RobustScaler(), FunctionTransformer(np.clip, kw_args={"a_min": -8, "a_max": 8}),
                                 LogisticRegression(C=1., max_iter=500))
        for name, model in [("logistic", logistic), ("hgb", HistGradientBoostingClassifier(**HGB))]:
            model.fit(train[features], y)
            rows.loc[current, name] = model.predict_proba(test)[:, 1]
    available = rows.prior.notna()
    for model in MODELS:
        assert rows[model].notna().equals(available)
        assert rows.loc[available, model].between(0, 1).all()
    return rows, pd.DataFrame(training)


def scores(rows):
    result = []
    for block in ["all", *range(WEEKS // BLOCK_WEEKS)]:
        selected = rows if block == "all" else rows[rows.fold_id.floordiv(BLOCK_WEEKS).eq(block)]
        scored = selected.dropna(subset=["returned", *MODELS])
        y = scored.returned.to_numpy(dtype=int)
        for model in MODELS:
            p = scored[model].to_numpy()
            result.append(dict(block=block, model=model, start_date=selected.date.min(), end_date=selected.date.max(),
                               pullbacks=len(selected), unknown=int(selected.returned.isna().sum()),
                               scored=len(y), returns=int(y.sum()), base_rate=y.mean(),
                               mean_probability=p.mean(), auc=roc_auc_score(y, p) if np.unique(y).size == 2 else np.nan,
                               brier=brier_score_loss(y, p)))
    return pd.DataFrame(result)


def brier_comparison(rows):
    scored = rows.dropna(subset=["returned", *MODELS]).copy()
    y = scored.returned.to_numpy(dtype=int)
    weekly = scored.groupby("fold_id").size().to_frame("n")
    for name in MODELS:
        losses = (scored[name] - y) ** 2
        weekly[name] = losses.groupby(scored.fold_id).sum()
    # Resample consecutive blocks of four evaluated weeks, identically for each model.
    rng = np.random.default_rng(SEED)
    n = len(weekly)
    starts = rng.integers(0, n, size=(4000, (n + 3) // 4))
    samples = ((starts[:, :, None] + np.arange(4)) % n).reshape(4000, -1)[:, :n]
    comparisons = []
    for name in MODELS[1:]:
        gain = (weekly.prior - weekly[name]).to_numpy()
        estimates = gain[samples].sum(axis=1) / weekly.n.to_numpy()[samples].sum(axis=1)
        lo, hi = np.percentile(estimates, [2.5, 97.5])
        comparisons.append(dict(model=name, prior_minus_model_brier=gain.sum()/weekly.n.sum(), lo=lo, hi=hi))
    return pd.DataFrame(comparisons)


def main():
    source = DATA / "paths.parquet"
    features = json.loads((DATA / "features.json").read_text())["EARLY_FEATURES"]
    assert len(features) == len(set(features)) == 10
    paths = pd.read_parquet(source, columns=["origin_id", "date", "fold_id", "signal_ns", "decision_ns",
                                              "retest_ns", "exit_base", "status", *features])
    with threadpool_limits(limits=1):
        rows, training = predict(paths, targets(paths), features)
    OUT.mkdir(parents=True, exist_ok=True)
    rows[["origin_id", "date", "fold_id", "decision_ns", "status", "returned", "mature_ns",
          *MODELS]].to_parquet(OUT/"predictions.parquet", index=False)
    training.to_csv(OUT/"training.csv", index=False)
    scores(rows).to_csv(OUT/"metrics.csv", index=False)
    brier_comparison(rows).to_csv(OUT/"brier_differences.csv", index=False)
    receipt = dict(source_sha256=sha256(source.read_bytes()).hexdigest(), features=features,
                   target="First executable return to entry after a positive pullback, before base exit signal",
                   training_minimum=MIN_TRAIN, hgb=HGB, weeks_per_block=BLOCK_WEEKS,
                   pullbacks=len(rows), positives=int(rows.returned.eq(1).sum()),
                   negatives=int(rows.returned.eq(0).sum()), unknown=int(rows.returned.isna().sum()),
                   predicted=int(rows.prior.notna().sum()), scored=int((rows.prior.notna() & rows.returned.notna()).sum()))
    (OUT/"receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
