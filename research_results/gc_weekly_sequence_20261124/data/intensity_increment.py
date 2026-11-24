"""Within-group and week-paired audit of the simple arrival-rate controls."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from weight_profile import weighting


HERE = Path(__file__).resolve().parent
MODELS = ["run_seconds", "intensity", "intensity_run", "intensity_run_p"]


def paired_interval(differences):
    values = np.asarray(differences)
    generator = np.random.default_rng(42617)
    # Resample contiguous weekly blocks, wrapping the last block to week 1.
    starts = generator.integers(len(values), size=(4000, (len(values) + 3) // 4))
    index = ((starts[:, :, None] + np.arange(4)) % len(values)).reshape(len(starts), -1)
    estimates = values[index[:, :len(values)]].mean(axis=1)
    return np.quantile(estimates, [.025, .975])


def main():
    original = pd.read_parquet(HERE / "meta.parquet")
    arrays = np.load(HERE / "arrays.npz")
    original["y"] = arrays["y_break"]
    original["direction"] = arrays["y_dir"][:, 1]
    original["raw"] = arrays["p_break"]
    predictions = pd.read_parquet(HERE / "intensity_oof.parquet")
    data = original.merge(predictions.drop(columns=["date", "fold_id"]), on="origin_id", validate="one_to_one")
    assert len(data) == 44200
    groups = [("all", data), *[(f"Re{int(k[0] * 100)}_{k[1]}", g)
                               for k, g in data.groupby(["scale", "family"])]]
    scores, comparisons = [], []
    for group, population in groups:
        for task in ["y", "direction"]:
            g = population.dropna(subset=[task])
            columns = {k: f"{task}_{k}" for k in MODELS}
            if task == "y":
                columns["raw"] = "raw"
            weekly = {}
            for model, column in columns.items():
                for scheme in ["each_slot", "each_date_then_mechanic"]:
                    weights = weighting(g, scheme)
                    auc = roc_auc_score(g[task], g[column], sample_weight=weights)
                    brier = np.average((g[task]-g[column])**2, weights=weights)
                    scores.append(dict(group=group, task=task, model=model, weight=scheme, n=len(g),
                                       pooled_auc=auc, brier=brier, mean=np.average(g[column], weights=weights),
                                       observed=np.average(g[task], weights=weights)))
                rows = []
                for fold, week in g.groupby("fold_id"):
                    if week[task].nunique() < 2:
                        continue
                    rows.append((fold, roc_auc_score(week[task], week[column]),
                                 np.mean((week[task]-week[column])**2)))
                weekly[model] = pd.DataFrame(rows, columns=["fold_id","auc","brier"]).set_index("fold_id")
            pairs = [("run_seconds", "intensity_run"), ("intensity", "intensity_run"),
                     ("intensity_run", "intensity_run_p")]
            if task == "y":
                pairs.append(("raw", "intensity_run_p"))
            for old, new in pairs:
                difference = weekly[new] - weekly[old]
                for metric in ["auc", "brier"]:
                    delta = difference[metric]
                    lo, hi = paired_interval(delta)
                    comparisons.append(dict(group=group, task=task, base=old, addition=new, metric=metric,
                                            weeks=len(delta), delta=delta.mean(), ci_low=lo, ci_high=hi,
                                            improved_weeks=int((delta > 0 if metric == "auc" else delta < 0).sum())))
    pd.DataFrame(scores).to_csv(HERE / "intensity_breakdown.csv", index=False)
    out = pd.DataFrame(comparisons)
    out.to_csv(HERE / "intensity_increment.csv", index=False)
    print(out.query("group == 'all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
