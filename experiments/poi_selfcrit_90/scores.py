"""Matched-landmark probability diagnostics; bootstrap resamples whole trading dates."""
import numpy as np
import pandas as pd

from .learn import LABELS, PROBS


def day_interval(values, date):
    by_day = pd.DataFrame({"v": values, "d": date}).groupby("d").v.agg(["sum", "count"])
    if len(by_day) < 5:
        return np.nan, np.nan
    i = np.random.default_rng(895).integers(len(by_day), size=(2000, len(by_day)))
    sums = by_day["sum"].to_numpy()[i].sum(axis=1)
    counts = by_day["count"].to_numpy()[i].sum(axis=1)
    return tuple(np.quantile(sums / counts, [.025, .975]))


def evaluate(raw, out):
    d = raw[raw.outcome.isin(LABELS)].copy()
    y = pd.Categorical(d.outcome, categories=LABELS).codes
    p = d[PROBS].to_numpy()
    d["logloss"] = -np.log(np.clip(p[np.arange(len(p)), y], 1.e-9, 1))
    d["brier"] = np.square(p - np.eye(len(LABELS))[y]).sum(axis=1)
    d["accuracy"] = p.argmax(axis=1) == y
    d["continued"] = y == 0
    summaries, comparisons, bins = [], [], []
    keys = ["episode_id", "checkpoint_ns"]
    for split, population in d.groupby("split"):
        for cohort in ("all", "selected"):
            sample = population if cohort == "all" else population[population.selected]
            if sample.empty:
                continue
            groups = {"all": sample, "updated": sample[sample.lag_min.gt(0)]}
            for k, g in sample.groupby("lag_min"):
                groups["lag_" + str(k)] = g
            for col in ("friction", "side", "boundary_now"):
                for k, g in sample[sample.lag_min.eq(3)].groupby(col):
                    groups[f"lag_3_{col}_{k}"] = g
            for landmark, g in groups.items():
                if g.empty:
                    continue
                base = dict(split=split, cohort=cohort, landmark=landmark)
                for arm, a in g.groupby("model"):
                    summaries.append(dict(**base, model=arm, n=len(a), episodes=a.episode_id.nunique(),
                                          days=a.date.nunique(), continues=int(a.continued.sum()),
                                          logloss=a.logloss.mean(), brier=a.brier.mean(),
                                          accuracy=a.accuracy.mean(), avg_p_continue=a.p_continue.mean()))
                score = g.pivot(index=keys, columns="model", values="logloss")
                dates = g[g.model.eq("critic")].set_index(keys).date.reindex(score.index)
                for alt in ("frozen", "clock", "geometry", "snapshot", "history", "gru"):
                    delta = score.critic - score[alt]
                    lo, hi = day_interval(delta, dates)
                    comparisons.append(dict(**base, arm="critic", comparator=alt, n=len(delta),
                                            day_count=dates.nunique(), delta_logloss=delta.mean(), lo=lo, hi=hi))
                for alt in ("snapshot_without_visits", "snapshot_without_vwap"):
                    delta = score.snapshot - score[alt]
                    lo, hi = day_interval(delta, dates)
                    comparisons.append(dict(**base, arm="snapshot", comparator=alt, n=len(delta),
                                            day_count=dates.nunique(), delta_logloss=delta.mean(), lo=lo, hi=hi))
            for (lag, arm), a in sample.groupby(["lag_min", "model"]):
                bucket = pd.cut(a.p_continue, np.linspace(0, 1, 6), include_lowest=True)
                for interval, q in a.groupby(bucket, observed=True):
                    bins.append(dict(split=split, cohort=cohort, lag_min=lag, model=arm, bin=str(interval),
                                     n=len(q), p_continue=q.p_continue.mean(), continued=q.continued.mean()))
    pd.DataFrame(summaries).to_csv(out / "forecast_scores.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "forecast_paired.csv", index=False)
    pd.DataFrame(bins).to_csv(out / "forecast_calibration.csv", index=False)
    raw[raw.model.eq("critic")].groupby(["split", "selected", "lag_min", "friction", "outcome"]).size().rename(
        "n").to_csv(out / "forecast_support.csv")
