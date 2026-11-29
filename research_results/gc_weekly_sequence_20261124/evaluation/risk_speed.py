"""Test whether the break score's occupancy use survives a recent brick-speed baseline."""
import json
import numpy as np
import pandas as pd
from ledger import HERE, OLD, RUN, NS
from risk_use import SHRINKAGE, TARGETS, summarize


def estimate(mask, prior, values):
    return (values[mask].sum(axis=0) + SHRINKAGE * prior) / (mask.sum() + SHRINKAGE)


def run(origin_ids=None):
    d = pd.read_parquet(RUN / "data/meta.parquet")
    source = pd.read_parquet(OLD / "data/opportunities.parquet", columns=["origin_id", "x_run_seconds"])
    d = d.merge(source, on="origin_id", validate="one_to_one")
    ledger = pd.read_parquet(HERE / "ledger.parquet", columns=["origin_id", "common", "week"])
    eligible = ledger.loc[ledger.common,"origin_id"] if origin_ids is None else origin_ids
    if origin_ids is not None and not set(origin_ids).issubset(set(ledger.origin_id)):
        raise ValueError("Duration requests must refer to outer forecast origins.")
    common = d.origin_id.isin(eligible).to_numpy()
    risk = pd.read_parquet(RUN / "mamba/runs/core/predictions.parquet",
                           columns=["origin_id", "p_break"]).set_index("origin_id")
    issued = d.origin_id.map(risk.p_break).to_numpy()
    valid = d.follow.notna().to_numpy()
    age = (d.exit_ns.to_numpy() - d.entry_ns.to_numpy()) / NS
    values = np.column_stack([age, age <= 60, age <= 180, age <= 300, d.follow < 0, d.follow <= -4])
    values[~valid] = np.nan
    flip = d.exit_reason.eq("reverse").to_numpy()
    speed = d.x_run_seconds.to_numpy()
    mechanic = d.groupby(["scale", "family", "side"]).ngroup().to_numpy()
    session = d.session_bucket.to_numpy()
    row = np.arange(len(d))
    predictions = {name: np.full_like(values, np.nan) for name in
                   ["mechanic_session", "speed", "speed_plus_mamba", "mechanic_session_plus_mamba"]}
    folds = json.loads((RUN / "data/folds.json").read_text())
    for fold in folds:
        past = (row < fold["train_stop"]) & valid
        current = (row >= fold["test_start_idx"]) & (row < fold["test_stop"]) & common
        if not current.any():
            continue
        assert d.loc[past, "label_available_ns"].max() < d.loc[current, "signal_ns"].min()
        for kind in np.unique(mechanic[current]):
            within = mechanic == kind
            history = past & within
            cutoffs = np.quantile(speed[history & np.isfinite(speed)], [.2, .4, .6, .8])
            speed_group = np.where(np.isfinite(speed), np.searchsorted(cutoffs, speed, side="right"), -1)
            before_rate = flip[history].mean()
            before_branch = []
            for sign in [False, True]:
                support = history & (flip == sign)
                if not support.any():
                    support = past & (flip == sign)
                before_branch.append(values[support].mean(axis=0))
            for bucket in np.unique(session[current & within]):
                selected = current & within & (session == bucket)
                sample = history & (session == bucket)
                rate = estimate(sample, before_rate, flip)
                branch = [estimate(sample & (flip == sign), mean, values)
                          for sign, mean in zip([False, True], before_branch)]
                for level in np.unique(speed_group[selected]):
                    slots = selected & (speed_group == level)
                    prev = sample & (speed_group == level)
                    local = [estimate(prev & (flip == sign), mean, values)
                             for sign, mean in zip([False, True], branch)]
                    speed_rate = estimate(prev, rate, flip)
                    for name, means, weight in [
                        ("mechanic_session", branch, rate),
                        ("mechanic_session_plus_mamba", branch, issued[slots,None]),
                        ("speed", local, speed_rate),
                        ("speed_plus_mamba", local, issued[slots,None]),
                    ]:
                        predictions[name][slots] = means[0] + weight*(means[1]-means[0])
    frames = []
    for name, data in predictions.items():
        assert np.isfinite(data[common]).all()
        frame = pd.DataFrame(data[common], columns=["pred_"+key for key in TARGETS])
        frame[list(TARGETS)] = values[common]
        frame["risk_source"] = name
        frame["origin_id"] = d.loc[common,"origin_id"].to_numpy()
        frame = frame.merge(ledger[["origin_id","week"]], on="origin_id", validate="one_to_one")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def censored_bounds(predictions):
    """Sharp worst-case bounds for the mean paired loss difference including every unknown."""
    indexed = predictions.set_index(["risk_source", "origin_id"])
    reference = indexed.loc["speed"].sort_index()
    challenger = indexed.loc["speed_plus_mamba"].sort_index()
    assert reference.index.equals(challenger.index)
    rows = []
    for target in TARGETS:
        real = reference[target].to_numpy()
        left = reference["pred_" + target].to_numpy()
        right = challenger["pred_" + target].to_numpy()
        known = np.isfinite(real)
        if target == "seconds":
            # The actual exit trigger is capped at 900s; marking permits 100ms.
            # For absolute-error differences the extremes occur at the two endpoints.
            end = 900.1
            loss = np.abs
        else:
            end = 1.0
            loss = np.square
        observed = (loss(right[known]-real[known]) - loss(left[known]-real[known])).sum()
        start_diff = loss(right[~known]) - loss(left[~known])
        end_diff = loss(right[~known]-end) - loss(left[~known]-end)
        rows.append(dict(target=target, known=known.sum(), unknown=(~known).sum(),
                         known_only_difference=observed/known.sum(),
                         all_slots_worst_difference=(observed+np.maximum(start_diff,end_diff).sum())/len(real),
                         all_slots_best_difference=(observed+np.minimum(start_diff,end_diff).sum())/len(real)))
    pd.DataFrame(rows).to_csv(HERE / "risk_speed_bounds.csv", index=False)


if __name__ == "__main__":
    forecasts = run()
    summarize(forecasts, control="speed", output="risk_speed")
    censored_bounds(forecasts)
