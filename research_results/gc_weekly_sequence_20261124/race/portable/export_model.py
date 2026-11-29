"""Workspace-side export of the two trained components, prior statistics and independent reference."""
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from export_native import HERE, OLD, RUN


def dump(file, data):
    (HERE / file).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def save(frame, file):
    frame.to_parquet(HERE / file, index=False, compression="zstd")


def branches(train, grid, field):
    """Rebuild smoothing from prior matured targets, independently of the forecast week's stored tables."""
    obs = train.dropna(subset=[field]).copy()
    obs["weight"] = 1 / obs.groupby(["date", "base"])[field].transform("count")
    obs["weight"] /= obs.groupby("date").weight.transform("sum")
    obs["weight"] /= obs.weight.mean()
    obs["weighted"] = obs.weight * obs[field]
    out = np.full(len(grid), obs.weighted.sum()/obs.weight.sum())
    for key, shrink in [(["k"], 0.), (["base", "k"], 32.), (["base", "session", "k"], 64.)]:
        current = obs.groupby(key, as_index=False).agg(weight=("weight","sum"), total=("weighted","sum"))
        table = grid[key].merge(current, on=key, how="left", sort=False, validate="m:1").fillna(0)
        denom = table.weight.to_numpy() + shrink
        out = np.divide(table.total.to_numpy() + shrink * out, denom, out=out.copy(), where=denom > 0)
    return out


def export_models():
    original = RUN / "data"
    week = json.loads((original / "folds.json").read_text())[-1]
    model_name = week["test_start"]
    config = json.loads((original / "schema.json").read_text())
    identity = ["origin_id","date","utc_date","symbol","epoch","segment_start","signal_ns","side","scale","family","mid","session_bucket"]
    dump("schema.json", dict(identity=identity, break_features=config["break_features"],
         race_features=config["static_names"]+["external"], prediction_week=week["test_start"]))
    shutil.copyfile(RUN / "race" / f"{model_name}_race_tree.cbm", HERE / "race.cbm")
    risk = joblib.load(original / "break_models" / f"{model_name}.joblib")
    assert len(risk.classes_) == 2 and risk.classes_[1] == 1
    trees = []
    for level in risk._predictors:
        assert len(level) == 1 and not np.any(level[0].nodes["is_categorical"])
        nodes = level[0].nodes
        trees.append({k: nodes[k].tolist() for k in (
            "value", "feature_idx", "num_threshold", "missing_go_to_left", "left", "right", "is_leaf")})
    dump("break_trees.json", dict(intercept=float(risk._baseline_prediction[0,0]), trees=trees))
    # Unpickle once in the source project. The extracted replay uses only numeric trees and native CatBoost.
    dates = pd.read_parquet(original / "meta.parquet")
    train = dates.iloc[:week["train_stop"]].copy()
    labels = pd.read_parquet(original / "race_labels.parquet").set_index("origin_id").loc[train.origin_id]
    bank = np.load(original / "arrays.npz")
    train["k"] = labels.race_class.to_numpy()
    train["base"] = train.scale.astype(int).astype(str) + "/" + train.family
    train["session"] = train.session_bucket
    train["reach"] = bank["y_reach"][:len(train),1]
    train["direction"] = bank["y_dir"][:len(train),1]
    train["race_maturity_ns"] = labels.race_maturity_ns.to_numpy()
    first_week_signal = int(dates.signal_ns.iat[week["test_start_idx"]])
    maturity = ["label_available_ns","maturity_5_ns","maturity_15_ns","maturity_30_ns","race_maturity_ns"]
    last_known = int(train[maturity].max(axis=1).max())
    assert last_known < first_week_signal
    mature = train[train.k >= 0]
    grid = pd.MultiIndex.from_product([sorted(train.base.unique()),sorted(train.session.unique()),range(6)],
                                      names=["base","session","k"]).to_frame(index=False)
    grid["reach"] = branches(mature, grid, "reach")
    grid["follow_if_reached"] = branches(mature, grid, "direction")
    grid.loc[grid.k.isin([0,1,3,4]), "reach"] = 1.
    grid.loc[grid.k.eq(5), "reach"] = 0.
    grid.loc[grid.k.isin([0,3]), "follow_if_reached"] = 1.
    grid.loc[grid.k.isin([1,4]), "follow_if_reached"] = 0.
    save(grid, "conditional.parquet")
    opportunity = pd.read_parquet(OLD / "data/opportunities.parquet")
    native_feat = pd.read_parquet(OLD / "features/features.parquet")
    last = opportunity[opportunity.date.ge(week["test_start"]) & opportunity.fixed_slot].copy()
    last = last.merge(native_feat[[c for c in native_feat if c.startswith(("c_","t_","o_")) or c in ["origin_id","session_bucket"]]],
                      on="origin_id", validate="1:1")
    last["m_scale"], last["m_side"] = last.scale, last.side
    last["m_confirmation"] = last.family.map({"trend2":2,"trend3":3})
    last[config["break_features"]] = last[config["break_features"]].astype(np.float32)
    save(last[identity+config["break_features"]], "example_inputs.parquet")
    save(last[last.exit_ns.ge(0)][["origin_id","exit_ns","long","short"]].rename(columns={"exit_ns":"closed_ns"})
         .sort_values(["closed_ns","origin_id"]), "example_settlements.parquet")
    pred = pd.read_parquet(RUN / "race/predictions.parquet").query("variant == 'race_tree' and fold_id == 43")
    ref = pred[["origin_id","p_break","p_reach","p_follow"]].copy()
    cond = pd.read_parquet(RUN / "race/conditional.parquet")
    ref = ref.merge(cond[["origin_id"] + [f"p_tree_{i}" for i in range(6)]], on="origin_id", validate="1:1")
    # Verify the source serialized external model before exporting its numeric form.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        predicted = risk.predict_proba(last[config["break_features"]].to_numpy(np.float32))[:,1].astype(np.float32)
    np.testing.assert_array_equal(predicted, ref.set_index("origin_id").loc[last.origin_id].p_break)
    sys.path.insert(0, str(RUN / "allocation"))
    from independent_feedback import read_inputs, context_and_global
    offers, keys = read_inputs()
    asks, _ = context_and_global(offers, keys, 100, 0.)
    offers["asked"] = np.where(asks, offers.action, 0)
    offers["accepted"] = False
    available = -1
    for i, row in enumerate(offers.itertuples()):
        if row.asked and row.signal_ns >= available:
            offers.at[i, "accepted"] = True
            available = row.close_100 if row.close_100 >= 0 else row.signal_ns + 901 * 10**9
    assert abs(offers.loc[offers.accepted, "cash_100"].sum() - 293.3) < 1e-7
    offers["phase"] = [key[0] for key in keys]
    offers["vwap_side"] = [key[-1] for key in keys]
    historical = offers[offers.fold_id.between(35, 42)].copy()
    known_history = historical[historical.close_100.ge(0) & historical.close_100.lt(first_week_signal)].copy()
    assert known_history.cash_100.notna().all()
    keep = ["origin_id","week","signal_ns","close_100","base","phase","action","vwap_side","cash_100"]
    save(known_history[keep].rename(columns={"close_100":"closed_ns","cash_100":"forward_net"}), "shadow_history.parquet")
    last_offers = offers[offers.fold_id.eq(43)].copy()
    final = last_offers.set_index("origin_id")
    ref["action"] = ref.origin_id.map(final.action).fillna(0).astype(int)
    ref["asked"] = ref.origin_id.map(final.asked).fillna(0).astype(int)
    ref["accepted"] = ref.origin_id.isin(final.index[final.accepted])
    ref["known_cash"] = ref.origin_id.map(final.cash_100).where(ref.accepted)
    (HERE / "reference").mkdir(exist_ok=True)
    save(ref, "reference/archived_scores.parquet")
    from score import score
    scored = score(last[identity+config["break_features"]])
    readable = scored[["origin_id","date","signal_ns","base","phase","side","p_break","p_reach","p_follow",
                       "vwap_side","shadow_count","shadow_mean_shrunk","action","asked","physical_side"]].copy()
    readable = readable.merge(ref[["origin_id","accepted","known_cash"]], on="origin_id", validate="1:1")
    readable.insert(2, "signal_utc", pd.to_datetime(readable.signal_ns,unit="ns",utc=True).astype(str))
    readable["decision"] = np.select([readable.action.eq(0),readable.asked.eq(0),~readable.accepted,
                                      readable.physical_side.eq(1)],["wait_confidence","wait_context","capital_occupied","long"],"short")
    readable.to_csv(HERE / "reference/decisions.csv", index=False)
    # No marginal final-week proposal is vetoed; validate the veto on a prior real week.
    earlier = offers[offers.fold_id.eq(39)]
    earlier_history = offers[offers.fold_id.between(31,38) & offers.close_100.ge(0)
                             & offers.close_100.lt(earlier.signal_ns.min())]
    save(earlier[["origin_id","signal_ns","base","phase","action","vwap_side","p_follow","asked"]],
         "reference/veto_examples.parquet")
    save(earlier_history[keep].rename(columns={"close_100":"closed_ns","cash_100":"forward_net"}),
         "reference/veto_history.parquet")
    local = json.loads((OLD / "data/schema.json").read_text(encoding="utf-8"))
    minute = json.loads((OLD / "features/schema.json").read_text(encoding="utf-8"))
    dump("input_contract.json", dict(units="USD per ounce, price steps 2 and 5, MBO receive times in UTC ns",
        mechanical=local["model_input_groups"], local_missing=local["missingness"], clock=minute["clock"],
        clock_windows=minute["civil_windows"], landmarks=minute["landmarks"], history_horizons=minute["horizons_minutes"],
        block_cuts=minute["cut_points_from_oldest_minute"], history_channels=minute["channel_definitions"],
        history_visibility=minute["visibility"], branch_classes=dict(enumerate(
            ["favourable ±4 hit","adverse ±4 hit","opposite physical brick first",
             "favourable hit tied to opposite brick","adverse hit tied to opposite brick","neither by horizon"]))))
    import hashlib
    import importlib.metadata
    source_files = [original/"break_models"/(model_name+".joblib"), RUN/"race"/(model_name+"_race_tree.cbm"),
                    original/"race_labels.py", original/"race_labels.parquet", original/"folds.json", original/"schema.json",
                    RUN/"race/train.py", OLD/"data/build.py", OLD/"features/build_features.py",
                    RUN/"allocation/session_rule.py", RUN/"allocation/session_controls.py", RUN/"anchor/release.py"]
    project = OLD.parents[1]
    digests = {p.relative_to(project).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    dump("source_lineage.json", dict(sha256=digests, generation_versions={p:importlib.metadata.version(p)
        for p in ["numpy","pandas","pyarrow","scikit-learn","catboost","tzdata"]}))
    controls = dict(calendar_train_first=train.date.min(), calendar_train_last=train.date.max(),
        train_candidates=len(train), race_known=len(mature), earlier_dates=week["train_dates"],
        prior_last_signal_ns=int(train.signal_ns.max()), latest_prior_outcome_maturity_ns=last_known,
        forecast_week=model_name, test_observed=[week["observed_start"],week["observed_end"]],
        first_forecast_signal_ns=first_week_signal, embargo_minutes=31, week_shadow_proposals=len(historical),
        week_shadow_resolved=len(known_history), shadow_week_start=str(historical.week.min()),
        shadow_week_last=str(historical.week.max()), shadow_latest_maturity_ns=int(known_history.close_100.max()),
        raw_test_slots=len(last), basic_qualified=len(last_offers), context_asked=int((last_offers.asked != 0).sum()),
        accepted=int(ref.accepted.sum()), known=int(ref.known_cash.notna().sum()), net=float(np.round(ref.known_cash.sum(), 6)))
    dump("snapshot.json", controls)
    print(controls)


if __name__ == "__main__":
    export_models()
