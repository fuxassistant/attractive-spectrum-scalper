"""Weekly estimates of executable reach and conditional first direction."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[3]
BANK = ROOT / "research_results/gc_weekly_sequence_20261124/data"
BASE = ROOT / "research_results/renko_passage_atlas"
OUT = BASE / "models"
HEADS = ["long", "short", "first"]
GEOMETRY = ["m_scale", "m_confirmation", "m_side", "x_spread", "x_previous_run",
            "x_batch", "x_stretch", "x_run_seconds", "x_run_dollars", "x_today_range",
            "x_position", "x_prior_range", "c_session_asia", "c_session_london",
            "c_session_america", "c_session_london_america"]
SETTINGS = dict(max_iter=28, max_leaf_nodes=5, max_bins=63, min_samples_leaf=70,
                learning_rate=.07, l2_regularization=3., early_stopping=False, random_state=3027)
OBS_NS = 1800_100_000_000


def matrix(include_map):
    meta = pd.read_parquet(BANK/"meta.parquet")
    schema = json.loads((BANK/"schema.json").read_text())["static_names"]
    with np.load(BANK/"arrays.npz") as bank:
        np.testing.assert_array_equal(bank["origin_id"], meta.origin_id.to_numpy())
        x = pd.DataFrame(bank["static"], columns=schema).loc[:, GEOMETRY]
    paths = pd.read_parquet(BASE/"paths.parquet").set_index("origin_id", verify_integrity=True).loc[meta.origin_id]
    np.testing.assert_array_equal(meta.entry_ns, paths.entry_ns)
    sets = {"base": list(GEOMETRY)}
    if include_map:
        levels = pd.read_parquet(BASE/"map_features.parquet").set_index("origin_id", verify_integrity=True).loc[meta.origin_id]
        families = json.loads((BASE/"map_groups.json").read_text(encoding="utf-8-sig"))
        for group in ["reversal", "timing", "map"]:
            cols = families[group]
            assert cols and set(cols).issubset(levels.columns)
            sets[group] = list(dict.fromkeys([*list(sets.values())[-1], *cols]))
        x = pd.concat([x, levels.loc[:,[c for c in sets["map"] if c not in x]].reset_index(drop=True)],axis=1)
    x = x.astype("float32").replace([np.inf,-np.inf], np.nan)
    y = np.column_stack([paths["long_state8_15"].map({"HIT":1., "MISS":0.}),
                         paths["short_state8_15"].map({"HIT":1., "MISS":0.}),
                         paths["race8_15"].map({"LONG":1., "SHORT":0.})])
    assert np.isfinite(y).sum(axis=0).min()>3000
    return meta, x, sets, y


def fit_variant(name, x, cols, meta, y):
    train_cut = meta.entry_ns.to_numpy() + OBS_NS
    folds = meta.fold_id.to_numpy()
    predictions = np.full((len(meta), 3), np.nan)
    group = pd.factorize(pd.MultiIndex.from_frame(meta[["scale", "family", "side", "session_bucket"]]))[0]
    receipts = []
    for week in range(44):
        now = folds == week
        cut = meta.loc[now, "signal_ns"].min()
        past = (folds < week) & (train_cut < cut) & (meta.entry_ns.to_numpy() >= 0)
        final = []
        record = {"variant": name, "fold": week, "cut": int(cut), "latest_label": int(train_cut[past].max())}
        for j, head in enumerate(HEADS):
            known = past & np.isfinite(y[:, j])
            assert train_cut[known].max() < cut
            values = y[known,j]
            record[f"train_{head}"] = int(known.sum())
            prior = (values.sum()+1)/(len(values)+2)
            if name == "prior":
                p = prior
            elif name == "context_prior":
                n = np.bincount(group[known], minlength=group.max()+1)
                sy = np.bincount(group[known], weights=values, minlength=len(n))
                p = ((sy + 40*prior)/(n+40))[group[now]]
            else:
                clf = HistGradientBoostingClassifier(**SETTINGS)
                clf.fit(x[known], values.astype(int))
                p = clf.predict_proba(x[now])[:,1]
                if week == 43:
                    final.append(clf)
            predictions[now, j] = p
        receipts.append(record)
        if week == 43 and final:
            file = OUT/f"{name}.joblib"
            joblib.dump((cols,final),file)
            check_cols,models=joblib.load(file)
            assert check_cols==cols
            np.testing.assert_allclose(predictions[now],np.column_stack([m.predict_proba(x[now])[:,1] for m in models]))
    test = folds >= 0
    rows = meta.loc[test, ["origin_id","fold_id"]].copy()
    rows["model"] = name
    rows[["p_long","p_short","p_first"]] = predictions[test]
    assert np.isfinite(predictions[test]).all()
    return rows,receipts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["base","map","all"],default="all")
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    meta, x, sets, y = matrix(stage!="base")
    variants={"prior":[],"context_prior":[],**sets}
    if stage=="map":
        variants={k:v for k,v in variants.items() if k in ["reversal","timing","map"]}
    with parallel_config(backend="loky",n_jobs=3,inner_max_num_threads=1):
        runs = Parallel()(delayed(fit_variant)(name, x.loc[:,cols].to_numpy().copy(), cols,meta,y)
                          for name,cols in variants.items())
    predictions=pd.concat([rows for rows,_ in runs],ignore_index=True)
    cuts=pd.DataFrame([row for _,receipts in runs for row in receipts])
    if stage=="base":
        predictions.to_parquet(OUT/"base_predictions.parquet",index=False)
        cuts.to_csv(OUT/"base_cuts.csv",index=False)
        return
    if stage=="map":
        predictions=pd.concat([pd.read_parquet(OUT/"base_predictions.parquet"),predictions],ignore_index=True)
        cuts=pd.concat([pd.read_csv(OUT/"base_cuts.csv"),cuts],ignore_index=True)
    predictions.to_parquet(OUT/"predictions.parquet",index=False)
    cuts.to_csv(OUT/"cuts.csv",index=False)
    assert len(predictions) == 44200*6 and (cuts.latest_label < cuts.cut).all()
    files=[BASE/"paths.parquet", BASE/"map_features.parquet", BASE/"map_groups.json", BANK/"arrays.npz"]
    receipt=dict(groups=sets, settings=SETTINGS, folds=44, predictions_per_model=44200,
                 hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (OUT/"training.json").write_text(json.dumps(receipt,indent=2))
    print("Completed", len(predictions), "weekly predictions",flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
