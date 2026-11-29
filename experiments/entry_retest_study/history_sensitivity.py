"""Repeat partial training histories to measure sensitivity to the chosen trading days."""
import json
import pandas as pd
from threadpoolctl import threadpool_limits

from evolution import BASE, OUT, collect_forecasts, evaluate


def main():
    bank = json.loads((BASE / "features.json").read_text())
    features = bank["EARLY_FEATURES"] + bank["RETEST_FEATURES"]
    assert len(features) == 21
    data = pd.read_parquet(BASE / "paths.parquet")
    primary = pd.read_csv(OUT / "scores.csv")
    results = [primary[primary.phase.eq("all")].assign(seed=163)]
    for seed in range(164, 172):
        predictions, _ = collect_forecasts(data, features, seed, (.25, .5))
        scores, _ = evaluate(data, predictions)
        results.append(scores[scores.phase.eq("all")].assign(seed=seed))
    pd.concat(results, ignore_index=True).to_csv(OUT / "subsample_sensitivity.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
