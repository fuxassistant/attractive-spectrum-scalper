"""Describe the five-field gate and exactly decompose its observed selected-action scores."""
from math import factorial

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .features import FEATURE_COLUMNS
from .models import KEY, OUT, load_data


def explain(model, background, point):
    # Exact marginal Shapley values against the common training rows; preserve joint
    # values of all coordinates borrowed from a background row.
    n_fields = background.shape[1]
    means = []
    for subset in range(1 << n_fields):
        input_rows = background.copy()
        for i, name in enumerate(background.columns):
            if subset & (1 << i):
                input_rows[name] = point[name]
        means.append(model.predict(input_rows).mean())
    contributions = np.zeros(n_fields)
    for i in range(n_fields):
        for subset, mean in enumerate(means):
            if subset & (1 << i):
                continue
            k = subset.bit_count()
            weight = factorial(k) * factorial(n_fields - k - 1) / factorial(n_fields)
            contributions[i] += weight * (means[subset | (1 << i)] - mean)
    np.testing.assert_allclose(means[0] + contributions.sum(), means[-1], atol=1e-12, rtol=0)
    return means[0], contributions


def main():
    data = load_data(FEATURE_COLUMNS)
    bundle = joblib.load(OUT / "models.joblib")
    fields = bundle["families"]["snapshot"]
    training = data.date.lt("2026-06-01") & data.either.notna()
    background = data.loc[training, fields]
    choices = pd.read_parquet(OUT / "choices.parquet", filters=[("policy", "==", "snapshot"), ("fold", "==", "test")])
    current = choices.merge(data[KEY + [f for f in fields if f != "risk"]], on=KEY, validate="1:1")
    current["spread_usd"] = current.spread_now_r * current.risk
    current["wall_gap_usd"] = current.wall_gap_r * current.risk
    current["max_score_r"] = current[["score_same_r", "score_flip_r"]].max(axis=1)
    selected = current.choice.ne(0)
    groups = {"selected": selected, "wait": ~selected,
              "wait_acceptance": ~selected & current.signal.eq("acceptance")}
    rows = []
    for name, mask in groups.items():
        prices = current.loc[mask]
        for key in [*fields, "spread_usd", "wall_gap_usd", "max_score_r"]:
            v = prices[key]
            rows.append(dict(cohort=name, field=key, n=len(v), minimum=v.min(), q25=v.quantile(.25),
                             median=v.median(), q75=v.quantile(.75), maximum=v.max()))
    pd.DataFrame(rows).to_csv(OUT / "snapshot_profile.csv", index=False)
    explanations = []
    for _, point in current.loc[selected].iterrows():
        name = "same_r" if point.choice == 1 else "flip_r"
        baseline, phi = explain(bundle["fits"][("snapshot", name)], background, point)
        np.testing.assert_allclose(point.max_score_r, baseline + phi.sum(), atol=1e-12, rtol=0)
        record = point[KEY + ["choice", "selected_cash", "signal", *fields]].to_dict()
        record.update(background_rows=len(background), baseline=baseline, score=point.max_score_r)
        record.update({"phi_" + f: v for f, v in zip(fields, phi)})
        explanations.append(record)
    pd.DataFrame(explanations).to_csv(OUT / "snapshot_explanations.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
