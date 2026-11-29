"""Transport clock-only execution-risk learning to POI decisions and compare local fits."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.landmark_level_routes.paths import NS
from .dataset import OUT
from .macro_forecast import METRICS


TARGETS = ["post_max_100ms_roundtrip_loss", "actual_roundtrip", "fill_spread"]
PRE = ["pre_" + c for c in METRICS]
FLOOR = "2026-04-01"


def fit_probability(x, y, training):
    usable = training & np.isfinite(x).all(1) & np.isfinite(y)
    fit = x[usable]
    median = np.median(fit, axis=0)
    scale = np.maximum(.2, fit.std(axis=0))
    known = np.isfinite(x).all(1)
    standard = np.clip((x[known] - median) / scale, -7, 7)
    model = LogisticRegression(C=.5, max_iter=400)
    model.fit(np.clip((fit - median) / scale, -7, 7), y[usable])
    p = np.full(len(x), np.nan)
    p[known] = model.predict_proba(standard)[:, 1]
    return p, int(usable.sum())


def matrices(g):
    old = np.log1p(g[PRE].to_numpy(dtype=float))
    current = np.log1p(g.spread_now.to_numpy(dtype=float))[:, None]
    wall = pd.to_datetime(g.signal, utc=True).dt.tz_convert("America/New_York")
    angle = (wall.dt.hour * 3600 + wall.dt.minute * 60 + wall.dt.second).to_numpy() * 2 * np.pi / 86400
    d = np.log1p(np.maximum(0, (g.deadline - g.signal).to_numpy() / NS))
    main = np.column_stack([old, current, np.sin(angle), np.cos(angle), d])
    flicker = g[["reversals", "spread_changes", "gross", "efficiency"]].to_numpy(dtype=float)
    return dict(current_spread=current, prefix=old, main=main, flicker=np.column_stack([main, np.log1p(flicker)]))


def to_binary(raw, cutoff):
    return np.where(np.isfinite(raw), (raw > cutoff + 1.e-8).astype(float), np.nan)


def transfer(g, clocks):
    train = clocks[clocks.two_clocks & clocks.day.lt(FLOOR) & clocks.known_prefix & clocks.known_post]
    limit = np.quantile(train.loc[~train.event, TARGETS[0]], .9)
    a = np.log1p(train[PRE].to_numpy(dtype=float))
    b = np.log1p(g[PRE].to_numpy(dtype=float))
    x = np.vstack([a, b])
    y = np.r_[to_binary(train[TARGETS[0]], limit), np.full(len(g), np.nan)]
    admitted = np.arange(len(x)) < len(a)
    p, n = fit_probability(x, y, admitted)
    return p[len(a):], n, float(limit), float(np.nanmean(y[:len(a)]))


def predictions(g, clocks):
    g = g.sort_values(["signal", "id"]).reset_index(drop=True)
    old = g.day.lt(FLOOR).to_numpy()
    weeks = pd.to_datetime(g.day).dt.to_period("W-SUN")
    configs = matrices(g)
    records, folds = [], []
    identifier = g[["id", "stage", "day", "split", "signal"]]
    p, n, cutoff, rate = transfer(g, clocks)
    records.append(identifier.assign(target=TARGETS[0], model="clock_transfer", cadence="frozen",
        p=p, actual=to_binary(g[TARGETS[0]], cutoff), boundary=cutoff, constant=rate, gate=np.nan))
    for target in TARGETS:
        raw = g[target].to_numpy()
        cut = float(np.nanquantile(raw[old], .9))
        y = to_binary(raw, cut)
        for mode, features in configs.items():
            result, num = fit_probability(features, y, old)
            # Gate threshold uses all scoring-eligible past signals without requiring future availability.
            level = float(np.nanquantile(result[old], .9))
            const = np.nanmean(y[old])
            records.append(identifier.assign(target=target, model=mode, cadence="frozen", p=result,
                actual=y, boundary=cut, constant=const, gate=level))
            folds.append(dict(stage=g.stage.iat[0], target=target, model=mode, cadence="frozen",
                decision=FLOOR, fitted=num, last_label_ns=int(g.loc[old & np.isfinite(y), "signal"].max()+10*NS),
                first_test_ns=int(g.loc[~old, "signal"].min()), training_positive=const, gate=level, cutoff=cut))
            if mode not in ("main", "flicker"):
                continue
            for week in sorted(weeks[~old].unique()):
                test = weeks.eq(week).to_numpy() & ~old
                bound = g.loc[test, "day"].min()
                # The first study week can start midweek at the fixed holdout date.
                train = g.day.lt(bound).to_numpy()
                assert g.loc[train, "signal"].max() + 10*NS < g.loc[test, "signal"].min()
                scores, num = fit_probability(features, y, train)
                rate = np.nanmean(y[train])
                gate = float(np.nanquantile(scores[train], .9))
                records.append(identifier.loc[test].assign(target=target, model=mode, cadence="weekly",
                    p=scores[test], actual=y[test], boundary=cut, constant=rate, gate=gate))
                folds.append(dict(stage=g.stage.iat[0], target=target, model=mode, cadence="weekly",
                    decision=bound, fitted=num, last_label_ns=int(g.loc[train & np.isfinite(y), "signal"].max()+10*NS),
                    first_test_ns=int(g.loc[test, "signal"].min()), training_positive=rate, gate=gate, cutoff=cut))
    return pd.concat(records, ignore_index=True), folds


def summarize(pred):
    records = []
    test = pred[pred.day.ge(FLOOR)]
    for conf, f in test.groupby(["stage", "target", "model", "cadence"]):
        for split, g in [("all", f), *list(f.groupby("split"))]:
            v = g.dropna(subset=["p", "actual"])
            y, p = v.actual.to_numpy(), v.p.to_numpy()
            blockade = v.p.gt(v.gate)
            records.append(dict(zip(["stage", "target", "model", "cadence"], conf)) |
                dict(split=split, decisions=len(g), scored=g.p.count(), evaluated=len(v), stress=int(y.sum()),
                     cutoff=v.boundary.iat[0], prevalence=y.mean(), mean_forecast=p.mean(),
                     brier=((p-y)**2).mean(), constant_brier=((v.constant-y)**2).mean(),
                     auc=roc_auc_score(y,p) if len(np.unique(y)) == 2 else np.nan,
                     blocked_with_label=blockade.sum(), stress_in_block=v.loc[blockade,"actual"].sum(),
                     stress_rate_blocked=v.loc[blockade,"actual"].mean(),
                     stress_rate_allowed=v.loc[~blockade,"actual"].mean()))
    return pd.DataFrame(records)


def run():
    original = pd.read_parquet(OUT / "poi_quote_risk_data.parquet")
    clocks = pd.read_parquet(OUT / "macro_prediction_inputs.parquet")
    all_preds, all_folds = [], []
    for _, f in original.groupby("stage"):
        pred, folds = predictions(f, clocks)
        all_preds.append(pred)
        all_folds.extend(folds)
    result = pd.concat(all_preds, ignore_index=True)
    splits = pd.DataFrame(all_folds)
    assert (splits.last_label_ns < splits.first_test_ns).all()
    assert not result.duplicated(["id", "stage", "target", "model", "cadence"]).any()
    result.to_parquet(OUT / "poi_quote_risk_predictions.parquet", index=False)
    summarize(result).to_csv(OUT / "poi_quote_risk_scores.csv", index=False)
    splits.to_csv(OUT / "poi_quote_risk_folds.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
