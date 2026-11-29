"""Offline scorer for the frozen Renko candidate. Input contains observations at signal time only."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from rebuild_example import one_position


HERE = Path(__file__).resolve().parent
PRIORITY = {"Re500/3":0, "Re500/2":1, "Re200/3":2, "Re200/2":3}


def break_probability(frame, model, columns):
    """Native published float32 input, fitted numerical sklearn HGB splits, then sigmoid."""
    values = frame[columns].to_numpy(dtype=np.float32)
    ix = np.arange(len(values))
    logit = np.full(len(values), model["intercept"], dtype=float)
    for tree in model["trees"]:
        nodes = {k: np.asarray(v) for k, v in tree.items()}
        index = np.zeros(len(values), dtype=int)
        while True:
            active = ~nodes["is_leaf"][index].astype(bool)
            if not active.any():
                break
            old = index[active]
            x = values[ix[active], nodes["feature_idx"][old]]
            left = np.where(np.isnan(x), nodes["missing_go_to_left"][old], x <= nodes["num_threshold"][old])
            index[active] = np.where(left, nodes["left"][old], nodes["right"][old])
        logit += nodes["value"][index]
    return (1 / (1 + np.exp(-logit))).astype(np.float32)


def contextual_decisions(signal, history):
    if history.origin_id.duplicated().any() or history.forward_net.isna().any():
        raise ValueError("Shadow ledger requires unique, resolved proposed-direction outcomes")
    if len(history) and not (history.closed_ns.between(history.signal_ns, signal.signal_ns.min(), inclusive="left")).all():
        raise ValueError("Shadow cash must have become known strictly before the first forecast")
    names = ["phase","base","action","vwap_side"]
    history_stats = defaultdict(lambda: [0, 0.])
    for row in history[names + ["forward_net"]].itertuples(index=False, name=None):
        for n in range(1, 5):
            node = history_stats[row[:n]]
            node[0] += 1
            node[1] += row[-1]
    count = np.zeros(len(signal), dtype=int)
    prior = np.full(len(signal), np.nan)
    for i, keys in enumerate(signal[names].itertuples(index=False, name=None)):
        if keys[2] == 0:
            continue
        score = 0.
        for n in range(1, 5):
            count[i], total = history_stats[keys[:n]]
            score = (total + 40 * score) / (40 + count[i])
        prior[i] = score
    restricted = (count >= 12) & (prior < 0) & (np.abs(signal.p_follow.to_numpy() - .5) < .075)
    return np.where(restricted, 0, signal.action), count, prior


def score(frame, history=None):
    schema = json.loads((HERE / "schema.json").read_text())
    required = schema["identity"] + schema["break_features"]
    if not len(frame) or list(frame.columns) != required:
        raise ValueError("Use the ordered identity and decision-time input columns in schema.json")
    if frame.origin_id.duplicated().any() or not frame.side.isin([-1, 1]).all():
        raise ValueError("Each mechanical candidate needs a unique ID and a valid side")
    inputs = frame.copy()
    risk_model = json.loads((HERE / "break_trees.json").read_text())
    inputs["external"] = break_probability(inputs, risk_model, schema["break_features"])
    model = CatBoostClassifier()
    model.load_model(str(HERE / "race.cbm"))
    features = schema["race_features"]
    assert list(model.feature_names_) == features
    p = np.zeros((len(inputs), 6))
    p[:,model.classes_.astype(int)] = model.predict_proba(inputs[features], thread_count=1)
    branches = pd.read_parquet(HERE / "conditional.parquet")
    lookup = pd.MultiIndex.from_arrays([inputs.scale.astype(int).astype(str) + "/" + inputs.family, inputs.session_bucket])
    reach = branches.pivot(index=["base","session"], columns="k", values="reach").loc[lookup].to_numpy()
    direction = branches.pivot(index=["base","session"], columns="k", values="follow_if_reached").loc[lookup].to_numpy()
    prob_reach = (p * reach).sum(axis=1)
    prob_fav = (p * reach * direction).sum(axis=1)
    out = inputs[["origin_id","date","signal_ns","side"]].copy()
    for i in range(6):
        out[f"p_tree_{i}"] = p[:,i]
    out["p_break"], out["p_reach"] = inputs.external, prob_reach
    out["p_follow"] = np.divide(prob_fav, prob_reach, out=np.full(len(out), .5), where=prob_reach > 0)
    out["action"] = np.select([out.p_follow >= .55, out.p_follow <= .45], [1,-1], default=0)
    out["base"] = "Re" + (100 * inputs.scale).astype(int).astype(str) + "/" + inputs.family.str[-1]
    out["priority"] = out.base.map(PRIORITY)
    if out.priority.isna().any():
        raise ValueError("Unsupported mechanical family or brick size")
    clock = pd.to_datetime(inputs.signal_ns, unit="ns", utc=True)
    ny, london = clock.dt.tz_convert("America/New_York").dt.hour, clock.dt.tz_convert("Europe/London").dt.hour
    out["phase"] = np.select([ny == 8, ny == 16, london == 8], ["NY open","NY close","London open"], inputs.session_bucket)
    out["vwap_side"] = np.where(inputs.o_day_vwap_dist.isna(), -1, (inputs.o_day_vwap_dist >= 0).astype(int))
    if history is None:
        history = pd.read_parquet(HERE / "shadow_history.parquet")
    out["asked"], out["shadow_count"], out["shadow_mean_shrunk"] = contextual_decisions(out, history)
    out["physical_side"] = out.side * out.asked
    return out.sort_values(["signal_ns","priority","origin_id"], kind="stable").reset_index(drop=True)


def settle(scores, publications):
    rows = scores.copy()
    rows["accepted"] = one_position(rows, publications, np.zeros(len(rows), dtype=int), rows.asked.to_numpy() != 0)
    marks = publications.set_index("origin_id", verify_integrity=True).reindex(rows.origin_id)
    signed = np.where(rows.physical_side == 1, marks.long, marks.short)
    rows["known_cash"] = np.where(rows.accepted, signed, np.nan)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, default=HERE/"example_inputs.parquet")
    cli.add_argument("--settlements", type=Path, help="Optional separate native settlement stream for account replay")
    cli.add_argument("--output", type=Path, help="Optional CSV destination")
    args = cli.parse_args()
    scores = score(pd.read_parquet(args.inputs))
    if args.settlements:
        scores = settle(scores, pd.read_parquet(args.settlements))
    print(f"Mechanical slots {len(scores)}, qualified {scores.action.ne(0).sum()}, requested {scores.asked.ne(0).sum()}")
    if "accepted" in scores:
        print(f"Admitted {scores.accepted.sum()}, known {scores.known_cash.count()}, net USD/oz {scores.known_cash.sum():.2f}")
    if args.output:
        scores.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
