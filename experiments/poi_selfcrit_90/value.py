"""Action-value probe at the first sustained friction visit of protected inventory.

Frozen before extension fit: squared-error regression of paired realized change in
structural R relative to protected HOLD, 16 boosting iterations for each action,
permissive improvement threshold max(0, median predicted advantage on calibration);
strictly activate only with 20 switched observations, positive daily bootstrap lower
bound and positive selected-parent calibration cash. One switch at most per TP.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .build import unique_parents
from .economics import OUT, account_matrix, catalog, one_day, parent_schedule
from .learn import forecast_blocks
from .scores import day_interval


ACTIONS = ["hold", "close", "reverse"]
GEOMETRY = ["x_risk", "x_dist_return", "x_side", "x_spread", "lag_min", "age_sec",
            "x_minutes_from_london", "x_prior_close_offset", "active_at_origin"]
EXTRA = ["x_near60", "x_move60", "x_eff300", "x_range300", "x_volume_per_range300",
         "x_vwap_gap300", "x_vwap_slope300", "x_vwap_gap1800", "x_vwap_sd1800",
         "x_r200_direction", "x_r500_direction", "x_r200_idle", "x_r500_idle",
         "x_b_break_n", "x_b_break_age_min", "x_b_break_wait_sec", "x_b_break_penetration",
         "x_b_reject_n", "x_b_reject_age_min", "x_b_reject_wait_sec", "x_b_reject_penetration"]
RELEASE_COLS = ["lag_min","age_sec","x_dist_return","x_risk","x_spread","x_range300","x_move60"]
P_RELEASE = ["exante_BACK", "exante_FORWARD", "exante_OTHER"]


def build():
    parents, _ = unique_parents()
    visits = pd.read_parquet(OUT / "visits.parquet", filters=[("visit", "=", 1)])
    assert visits.episode_id.is_unique
    events = visits.set_index("episode_id").visit_ns.to_dict()
    rows = parents[parents.episode_id.isin(events)]
    sources = {x["date"]: x for x in catalog()}
    jobs = [(day, sources[day], g, events) for day, g in rows.groupby("date")]
    out = []
    with ThreadPoolExecutor(2) as pool:
        for i, group in enumerate(pool.map(one_day, jobs), 1):
            out.extend(group)
            if i % 30 == 0:
                print("action-path dates", i, "of", len(jobs), flush=True)
    paths = pd.DataFrame(out)
    assert paths.episode_id.is_unique and len(paths) == len(visits)
    earlier = pd.read_parquet(OUT / "econ_visit_paths.parquet").set_index("episode_id")
    joined = paths.set_index("episode_id").loc[earlier.index]
    for field in ["hold_inc", "reverse_inc", "close_inc", "protected_live", "reverse_open", "reversal_size"]:
        np.testing.assert_allclose(earlier[field], joined[field], atol=1.e-8, equal_nan=True)
    paths.to_parquet(OUT / "value_paths.parquet", index=False)


def release_prior(data):
    labels = data.release.where(data.release.isin(["FORWARD", "BACK", "UNKNOWN"]), "OTHER")
    probability = pd.DataFrame(np.nan, columns=P_RELEASE, index=data.index)
    for tr, val in forecast_blocks(data):
        known = tr & labels.ne("UNKNOWN")
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=.025, max_iter=500))
        model.fit(data.loc[known, RELEASE_COLS], labels[known])
        columns = ["exante_" + c for c in model.classes_]
        probability.loc[val, :] = 0.
        probability.loc[val, columns] = model.predict_proba(data.loc[val, RELEASE_COLS])
    return probability


def choose(scores, threshold):
    scores = np.asarray(scores)
    largest = np.argmax(scores, axis=1)
    return np.where(scores.max(axis=1) > threshold, np.array(["close", "reverse"])[largest], "hold")


def utility(rows, choices):
    columns = [k + "_inc" for k in ACTIONS]
    idx = pd.Index(ACTIONS).get_indexer(choices)
    if (idx < 0).any():
        raise ValueError("Unrecognized action")
    pnl = rows[columns].to_numpy()[np.arange(len(rows)), idx]
    return (pnl - rows.hold_inc.to_numpy()) / rows.risk.to_numpy()


def trades_at_visit(hold, actions, name):
    d = hold.set_index("origin_id").copy()
    d["policy"] = name
    d["act_lag"] = d.act_lag.astype(float)
    requesting = actions[actions.choice.ne("hold")].set_index("origin_id")
    for action, g in requesting.groupby("choice"):
        idx = g.index
        np.testing.assert_allclose(d.loc[idx, "hold_inc"], g.hold_inc, equal_nan=True)
        d.loc[idx, "choice"] = action
        d.loc[idx, "act_lag"] = g.lag_min
        d.loc[idx, "extension"] = g[action + "_inc"]
        d.loc[idx, "fill_ns"] = g.decision_fill_ns
        d.loc[idx, "fill_px"] = g.decision_price
        d.loc[idx, "exit_time"] = g.decision_fill_ns if action == "close" else g.reverse_exit_ns
        d.loc[idx, "last_px"] = g.decision_price if action == "close" else g.reverse_exit_px
        if action == "reverse":
            d.loc[idx, "choice"] = np.select([g.reverse_open, g.reversal_size.eq(1)],
                                             ["reverse", "one_lot_close"], default="unknown_reverse")
            d.loc[idx, "attempted_reversal"] = True
            d.loc[idx, "newleg"] = g.fresh_pnl
            d.loc[idx, "counter_to_200_500"] = g.reverse_open & g.aligned200.eq(1) & g.aligned500.eq(1)
    return d.reset_index()


def action_model(data):
    # Stable in every comparison: before label resolution, every protected-live
    # case is forecast. Supervision uses common known native action branches.
    usable = data[P_RELEASE].notna().all(axis=1)
    tr = data.split.eq("train") & usable & data[["close_inc", "reverse_inc", "hold_inc"]].notna().all(axis=1)
    fut = data.split.ne("train")
    assert data.loc[tr, "date"].max() < data.loc[fut, "date"].min()
    pr = data[fut].copy()
    cal = pr.split.eq("cal")
    predictions, calibration, frozen = [], [], {}
    for name, cols in [("geometry", GEOMETRY), ("rich", GEOMETRY+EXTRA), ("with_forecast", GEOMETRY+EXTRA+P_RELEASE)]:
        fits, values = {}, []
        for action in ["close", "reverse"]:
            y = (data.loc[tr, action + "_inc"] - data.loc[tr, "hold_inc"]) / data.loc[tr, "risk"]
            mdl = HistGradientBoostingRegressor(max_iter=16, learning_rate=.1, max_leaf_nodes=7,
                      min_samples_leaf=35, l2_regularization=2, early_stopping=False, random_state=857)
            mdl.fit(data.loc[tr, cols], y)
            values.append(mdl.predict(pr[cols]))
            fits[action] = mdl
        values = np.stack(values, axis=1)
        threshold = max(0., np.median(values[cal].max(axis=1)))
        act = choose(values, threshold)
        cr = pr[cal]
        raw = utility(cr, act[cal])
        known = np.isfinite(raw)
        lo, hi = day_interval(raw[known], cr.loc[known, "date"].to_numpy())
        actual = known & cr.selected.to_numpy()
        interventions = (act[cal] != "hold") & known
        selected_cash = (raw[actual] * cr.loc[actual, "risk"]).sum()
        allowed = int(interventions.sum()) >= 20 and lo > 0 and selected_cash > 0
        calibration.append(dict(model=name, threshold_R=threshold, interventions=int(interventions.sum()),
                                decisions=len(cr), known=int(known.sum()), days=cr.date.nunique(),
                                mean_R=np.mean(raw[known]), day_lo_R=lo, day_hi_R=hi,
                                actual_selected_cash=selected_cash, strict=bool(allowed)))
        frozen[name] = dict(features=cols, estimators=fits, threshold=threshold, strict=bool(allowed))
        for gate in ["permissive", "strict"]:
            item = pr.copy()
            item["model"] = f"{name}_{gate}"
            item["choice"] = act if gate=="permissive" or allowed else np.full(len(pr), "hold")
            item["q_close_R"], item["q_reverse_R"] = values[:,0], values[:,1]
            predictions.append(item)
    for action in ACTIONS:
        predictions.append(pr.assign(model="always_"+action, choice=action))
    joblib.dump({"variants":frozen, "feature_source":"first known sustained friction, no future labels",
                 "release_features": RELEASE_COLS, "release_source":"visit_models.joblib geometry",
                 "training_known": int(tr.sum())}, OUT/"value_models.joblib", compress=3)
    pd.DataFrame(calibration).to_csv(OUT / "value_calibration.csv", index=False)
    return pd.concat(predictions, ignore_index=True)


def evaluate():
    visits = pd.read_parquet(OUT / "visits.parquet", filters=[("visit", "=", 1)])
    visits = pd.concat([visits, release_prior(visits)], axis=1)
    frozen = joblib.load(OUT/"visit_models.joblib")["variants"]["geometry"]
    expected = visits[visits.split.ne("train")]
    np.testing.assert_allclose(frozen["model"].predict_proba(expected[frozen["columns"]]),
                               expected[P_RELEASE].to_numpy(), atol=1.e-10)
    paths = pd.read_parquet(OUT / "value_paths.parquet")
    data = paths.merge(visits[["episode_id","visit_ns","release","selected", *GEOMETRY[1:3], *EXTRA,
                                *[c for c in GEOMETRY if c not in paths and c not in GEOMETRY[1:3]], *P_RELEASE]],
                       on="episode_id", validate="one_to_one")
    assert (data.checkpoint_ns == data.visit_ns).all()
    data["joint_known"] = data[["hold_inc","close_inc","reverse_inc"]].notna().all(axis=1)
    data.groupby(["split","selected","protected_live","joint_known"]).size().rename("n").to_csv(
        OUT / "value_coverage.csv")
    live = data[data.protected_live]
    pred = action_model(live)
    columns = ["model","origin_id","episode_id","date","split","selected","visit_ns","joint_known",
               "risk","choice","q_close_R","q_reverse_R",*P_RELEASE,"close_inc","hold_inc","reverse_inc",
               "reverse_open","fresh_pnl","reversal_size","protected_live"]
    pred[columns].to_parquet(OUT / "value_predictions.parquet", index=False)
    diagnostics = []
    for (name, split), part in pred.groupby(["model","split"]):
        for cohort in ["all", "selected"]:
            rows = part[part.selected] if cohort=="selected" else part
            delta = utility(rows, rows.choice)
            ok = np.isfinite(delta)
            good = rows[ok]
            lo, hi = day_interval(delta[ok], good.date.to_numpy())
            flips = good.choice.eq("reverse") & good.reverse_open
            cash = delta[ok] * good.risk.to_numpy()
            joint = rows.joint_known.to_numpy()
            diagnostics.append(dict(model=name, split=split, cohort=cohort, live=len(rows), known=int(ok.sum()),
                               switches=int(good.choice.ne("hold").sum()), closes=int(good.choice.eq("close").sum()),
                               reverse_requests=int(good.choice.eq("reverse").sum()), reversals=int(flips.sum()),
                               fresh_cash=good.loc[flips,"fresh_pnl"].sum(), change_cash=cash.sum(),
                               matched_all_actions=int(joint.sum()),
                               change_cash_matched_all=(delta[joint]*rows.loc[joint,"risk"]).sum(),
                               saved_cash=cash.clip(min=0).sum(), surrendered_cash=-cash.clip(max=0).sum(),
                               mean_change_R=np.mean(delta[ok]), ci_low_R=lo, ci_hi_R=hi))
    pd.DataFrame(diagnostics).to_csv(OUT/"value_paired.csv",index=False)
    baselines = pd.read_parquet(OUT / "econ_trades.parquet")
    hold = baselines[baselines.policy.eq("hold_all")]
    policies = [baselines[baselines.policy.isin(["hold_all", "hold", "hold30_previous", "old_close"])]]
    for name, g in pred[pred.selected].groupby("model"):
        policies.append(trades_at_visit(hold, g, name))
    trades = pd.concat(policies, ignore_index=True)
    ledger = account_matrix(trades, parent_schedule())
    ledger.to_parquet(OUT / "value_accounts.parquet", index=False)
    account_reports = []
    for (name, split), sub in ledger.groupby(["policy", "split"]):
        observed = sub.disposition.value_counts()
        for reference in ["old_close", "hold_all", "hold30_previous","geometry_permissive","rich_permissive"]:
            bench = ledger[(ledger.policy==reference) & (ledger.split==split)]
            a = sub.merge(bench[["decision_ns","cash_known","disposition"]], on="decision_ns",
                          validate="one_to_one",suffixes=("", "_base"))
            match = a.cash_known.notna() & a.cash_known_base.notna()
            v = a.loc[match, "cash_known"] - a.loc[match,"cash_known_base"]
            lo, hi = day_interval(v, a.loc[match,"date"])
            corrupt = a.disposition.isin(["unknown", "frozen"]) | a.disposition_base.isin(["unknown", "frozen"])
            complete = ~a.date.isin(a.loc[corrupt,"date"])
            pair = a.loc[complete, "cash_known"] - a.loc[complete, "cash_known_base"]
            lc, hc = day_interval(pair, a.loc[complete,"date"])
            account_reports.append(dict(policy=name,split=split,control=reference,planned=len(a),n_matched=match.sum(),
                accepted_known=observed.get("known",0),unknown=observed.get("unknown",0),
                displaced=observed.get("displaced",0),frozen=observed.get("frozen",0),
                matched_cash_delta=v.sum(),cash_known_total=sub.cash_known.sum(),mean_delta=v.mean(),lo=lo,hi=hi,
                complete_dates=a.loc[complete,"date"].nunique(),complete_date_rows=int(complete.sum()),
                complete_date_delta=pair.sum(),complete_date_mean_lo=lc,complete_date_mean_hi=hc))
    pd.DataFrame(account_reports).to_csv(OUT/"value_account_summary.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paths", action="store_true")
    args = p.parse_args()
    if args.paths:
        build()
    else:
        with threadpool_limits(2):
            evaluate()
