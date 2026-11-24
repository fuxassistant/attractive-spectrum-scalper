"""Fit trailing controllers on train days, select in February, seal March/April decisions then score."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline


BASE = ["width","spread","risk_unit","side","return_trigger","relative_position","delay_s",
        "target_left_R","stop_left_R","hour_sin","hour_cos"]
HISTORY = ["iterations","half_crossings","center_crossings","low_visits","high_visits",
           "low_visit_age_s","high_visit_age_s","low_shift_frac","high_shift_frac",
           "width_change_frac","center_shift_frac","outside_fraction","path_efficiency"]
ARMS = ["hard","grace","global_train","geom_net","geom_guard","history_net","history_guard"]
CHANNELS = ["net_delta","mae_delta","strict_probability","favorable_probability"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def has_table(day, name):
    if (day/(name+".parquet")).is_file():
        return True
    count = json.loads((day/"receipt.json").read_text(encoding="utf-8"))[name]
    if count:
        raise FileNotFoundError(day/(name+".parquet"))
    return False


def get_entries(root, dates):
    """Return only data known at the origin, or subsequently known when the entry fills."""
    blocks = []
    for date in dates:
        day = Path(root)/"days"/str(date)
        if not has_table(day,"entries"):
            continue
        x = pd.read_parquet(day/"origins.parquet")
        entries = pd.read_parquet(day/"entries.parquet")
        extras = [c for c in x if c not in entries]
        frame = entries.merge(x[["origin_id"]+extras],on="origin_id",validate="many_to_one")
        blocks.append(frame)
    return pd.concat(blocks, ignore_index=True).sort_values("entry_id").reset_index(drop=True)


def features(frame):
    x = frame[[c for c in BASE+HISTORY if c in frame]].copy()
    x["return_trigger"] = frame.entry_mode.eq("return").astype(int)
    x["relative_position"] = np.where(frame.side.eq(1),frame.position_frac,1-frame.position_frac)
    x["delay_s"] = frame.entry_offset_ns.where(frame.entry_status.eq(1))/1e9
    x["target_left_R"] = (frame.target_level-frame.entry_price)*frame.side/frame.risk_unit
    x["stop_left_R"] = (frame.entry_price-frame.stop_level)*frame.side/frame.risk_unit
    seconds = (frame.decision_ns//10**9)%86400
    x["hour_sin"] = np.sin(2*np.pi*seconds/86400)
    x["hour_cos"] = np.cos(2*np.pi*seconds/86400)
    return x.replace([np.inf,-np.inf],np.nan)


def read_outcomes(root, dates):
    return pd.concat([pd.read_parquet(Path(root)/"days"/str(date)/"outcomes.parquet",
        columns=["entry_id","policy_id","status","net","mae","hold_s","giveback","strict_ok","favorable_ok"])
        for date in dates if has_table(Path(root)/"days"/str(date),"outcomes")], ignore_index=True)


def common_matrix(entries, outcomes, ids):
    # Negatives never inferred from an unknown sibling. Complete fills used only for matched fitting/selection.
    outcomes = outcomes.set_index(["entry_id","policy_id"]).sort_index()
    positions = entries.loc[entries.entry_status.eq(1),"entry_id"]
    known = outcomes.status.eq(1).unstack().reindex(index=positions, columns=ids).eq(True).all(axis=1)
    positions = known[known].index
    x = entries.set_index("entry_id").loc[positions].reset_index()
    mats = [outcomes[c].unstack().loc[positions,ids].to_numpy(dtype=float)
            for c in ["net","mae","strict_ok","favorable_ok"]]
    mats[0] = mats[0] - mats[0][:,[0]]
    mats[1] = mats[1] - mats[1][:,[0]]
    return x,np.stack(mats,axis=2)


def fit_bundle(entries, outcomes, ids):
    x, y = common_matrix(entries,outcomes,ids)
    if len(x)<100 or x.date.nunique()<3 or ids[:2]!=[0,1]:
        raise ValueError("Insufficient training support or mismatch in hard/grace arm identities")
    weights = 1.0/x.groupby("date").entry_id.transform("size")
    means = np.average(y,weights=weights,axis=0)
    bundle = dict(ids=ids, means=means, global_train=int(np.argmax(means[:,0])),
                  train_dates=sorted(x.date.unique()), train_fills=len(x),models={})
    xf = features(x)
    for family, cols in [("geom",BASE),("history",BASE+HISTORY)]:
        cols = [c for c in cols if c in xf]
        model = make_pipeline(SimpleImputer(strategy="median",add_indicator=True),
            ExtraTreesRegressor(n_estimators=72,max_depth=6,min_samples_leaf=40,max_features=.8,n_jobs=3,
                                random_state=81271))
        # Match scales in the split objective, while predictions remain in original units.
        flat = y.reshape(len(y),-1)
        scales = np.maximum(flat.std(axis=0),.05)
        model.fit(xf[cols],flat/scales,extratreesregressor__sample_weight=weights/weights.mean())
        bundle["models"][family] = (model,cols,scales)
    return bundle


def predict_choices(bundle, entries):
    xf = features(entries)
    ids = np.array(bundle["ids"])
    n = len(entries)
    estimated = {}
    choices = {role:np.repeat(idx,n) for role,idx in [
        ("hard",0),("grace",1),("global_train",bundle["global_train"])]}
    for family,(model,cols,scales) in bundle["models"].items():
        pred = (model.predict(xf[cols])*scales).reshape(n,len(ids),4)
        estimated[family] = pred
        choices[family+"_net"] = np.argmax(pred[:,:,0],axis=1)
        guard = pred[:,:,0] - .25*np.maximum(0,pred[:,:,1])
        # Allow departure from hard only with a 0.10 USD/oz advantage and limited risk to favorable rate.
        guard[:,1:] -= .10
        guard[pred[:,:,3] < pred[:,0:1,3]-.02] = -np.inf
        guard[:,0] = 0
        choices[family+"_guard"] = np.argmax(guard,axis=1)
    if "global_selection" in bundle:
        choices["global_selection"] = np.repeat(bundle["global_selection"],n)
        choices["selected_adaptive"] = choices[bundle["selected_adaptive_role"]]
        choices["selected_including_fixed"] = choices[bundle["selected_role"]]
    meta = entries[["date","split","decision_ns","origin_id","entry_id","side","entry_mode","entry_status","prior_nine_date"]].copy()
    meta["sequential"] = entries.entry_mode.eq("return") & entries.side.eq(np.where(entries.position_frac.le(.5),1,-1))
    # No-exit decision exists on an unfilled entry. ID 0 is inert and keeps full slot coverage.
    frames = []
    for role, indices in choices.items():
        frames.append(meta.assign(role=role,policy_id=np.where(meta.entry_status.eq(1),ids[indices],0)))
    return pd.concat(frames,ignore_index=True), estimated


def mean_by_day(x, value):
    return pd.Series(value).groupby(x.date.to_numpy()).mean().mean()


def pick_families(bundle, entries, outcomes):
    x, y = common_matrix(entries,outcomes,bundle["ids"])
    if x.date.nunique()<2:
        raise ValueError("Insufficient selection dates")
    select_fixed = [mean_by_day(x, y[:,j,0]) for j in range(y.shape[1])]
    # Hard first in tie. Scoring fixed policy on selection has the same opportunity budget as every model.
    global_selection = int(np.argmax(select_fixed))
    options,_ = predict_choices(bundle,x)
    choices = {name: g.policy_id.to_numpy(dtype=int) for name,g in options.groupby("role")}
    choices["global_selection"] = np.repeat(global_selection,len(x))
    scores = {name:float(mean_by_day(x,y[np.arange(len(x)),indices,0])) for name,indices in choices.items()}
    ranking = ["hard","grace","global_train","global_selection","geom_net","geom_guard","history_net","history_guard"]
    adapt = ranking[4:]
    bundle.update(global_selection=global_selection,selection_fixed_scores=select_fixed,
        selection_scores=scores,selected_role=max(ranking,key=scores.get),selected_adaptive_role=max(adapt,key=scores.get),
        selection_dates=sorted(x.date.unique()),selection_fills=len(x))


def _join(choices, outcomes):
    cols = ["status","net","mae","hold_s","giveback","strict_ok","favorable_ok"]
    key = ["entry_id","policy_id"]
    ledger = choices.merge(outcomes[key+cols],on=key,how="left",validate="many_to_one")
    reference = outcomes.loc[outcomes.policy_id.eq(0),["entry_id"]+cols].set_index("entry_id").add_suffix("_hard")
    ledger = ledger.join(reference,on="entry_id")
    for suffix in ("","_hard"):
        status = "status"+suffix
        # Input studies can omit all exit rows for entries that never filled.
        ledger[status] = ledger[status].fillna(ledger.entry_status.where(ledger.entry_status.ne(1)))
        if ledger[status].isna().any():
            raise ValueError("Missing exit outcome after a known fill")
    ledger["known_net"] = ledger.net.where(ledger.status.eq(1),0.).mask(ledger.status.eq(2))
    return ledger


def evaluate(ledger, grid_counts):
    summaries, daily, intervals = [], [], []
    for kind, group in [("conditional_siblings",ledger),("sequential",ledger[ledger.sequential])]:
        for role,g in group.groupby("role"):
            pair = g[g.status.eq(1) & g.status_hard.eq(1)].copy()
            delta = pair.net - pair.net_hard
            summaries.append(dict(cohort=kind,role=role,eligible_siblings_or_slots=len(g),days=g.date.nunique(),
                entered=int(g.entry_status.eq(1).sum()),unknown=int(g.status.eq(2).sum()),known_pnl=g.known_net.sum(),
                nonhard_on_entries=int((g.policy_id.ne(0)&g.entry_status.eq(1)).sum()),paired_fills=len(pair),
                delta_net_sum=delta.sum(),mean_delta_net=delta.mean(),mean_delta_mae=(pair.mae-pair.mae_hard).mean(),
                mean_delta_giveback=(pair.giveback-pair.giveback_hard).mean(),net_p05=pair.net.quantile(.05),
                hard_net_p05=pair.net_hard.quantile(.05),early_close=int(pair.hold_s.lt(pair.hold_s_hard).sum()),
                early_better=int((pair.hold_s.lt(pair.hold_s_hard)&delta.gt(1e-7)).sum()),
                early_worse=int((pair.hold_s.lt(pair.hold_s_hard)&delta.lt(-1e-7)).sum()),
                strict_rate=pair.strict_ok.mean(),hard_strict_rate=pair.strict_ok_hard.mean(),
                favorable_rate=pair.favorable_ok.mean(),hard_favorable_rate=pair.favorable_ok_hard.mean()))
            summaries[-1]["all_grid_slots"] = sum(grid_counts.values()) if kind=="sequential" else np.nan
            diffday = delta.groupby(pair.date).sum().reindex(sorted(grid_counts),fill_value=0)
            for date,value in diffday.items():
                daily.append((kind,role,date,value,int((pair.date==date).sum())))
            rng = np.random.default_rng(4471)
            boot = rng.choice(diffday.values, size=(2500,len(diffday)),replace=True).sum(axis=1)
            intervals.append((kind,role,len(diffday),delta.sum(),*np.quantile(boot,[.025,.975]),int(diffday.gt(1e-7).sum())))
    return pd.DataFrame(summaries),pd.DataFrame(daily,columns=["cohort","role","date","paired_delta_sum","paired_fills"]),pd.DataFrame(
        intervals,columns=["cohort","role","days","paired_delta_sum","q025","q975","positive_days"])


def alternative_benchmarks(ledger,outcomes,policies,dates):
    lookup = outcomes.set_index(["entry_id","policy_id"])
    guard = policies.set_index("policy_id").stop_mode.map({"hard":0,"grace":1})
    if guard.isna().any():
        raise ValueError("Unknown stop guard")
    fixed = ledger[ledger.role.eq("global_selection")].set_index("entry_id").policy_id
    results = []
    for role in ["selected_adaptive","selected_including_fixed"]:
        rows = ledger[ledger.role.eq(role)&ledger.entry_status.eq(1)].copy()
        for comp,ids in [("matching_guard_no_trail",rows.policy_id.map(guard)),("frozen_global",rows.entry_id.map(fixed))]:
            other = lookup.reindex(pd.MultiIndex.from_arrays([rows.entry_id,ids]))
            for field in ["status","net","mae","giveback","hold_s","strict_ok","favorable_ok"]:
                rows["base_"+field] = other[field].to_numpy()
            for cohort, part in [("conditional_siblings",rows),("sequential",rows[rows.sequential])]:
                for period, p in [("all",part),("prior_nine",part[part.prior_nine_date]),
                                  ("other_days",part[~part.prior_nine_date])]:
                    paired = p[p.status.eq(1)&p.base_status.eq(1)]
                    delta = paired.net - paired.base_net
                    results.append(dict(role=role,comparator=comp,cohort=cohort,period=period,
                        filled_rows=len(p),paired=len(paired),incomplete=len(p)-len(paired),
                        net_delta=delta.sum(),mae_delta=(paired.mae-paired.base_mae).mean(),
                        giveback_delta=(paired.giveback-paired.base_giveback).mean(),
                        strict_rate_delta=paired.strict_ok.mean()-paired.base_strict_ok.mean() if len(paired) else np.nan,
                        favorable_rate_delta=paired.favorable_ok.mean()-paired.base_favorable_ok.mean() if len(paired) else np.nan))
                    day_delta = delta.groupby(paired.date).sum().reindex(dates[period],fill_value=0.).to_numpy()
                    if len(day_delta):
                        rng = np.random.default_rng(85214)
                        samples = rng.choice(day_delta,size=(2000,len(day_delta))).sum(axis=1)
                        results[-1].update(days=len(day_delta),day_sum_lo=np.quantile(samples,.025),day_sum_hi=np.quantile(samples,.975))
    return pd.DataFrame(results)


def permutation_control(choices,outcomes):
    data = outcomes.set_index(["entry_id","policy_id"])[["status","net"]]
    output = []
    for kind, panel in [("conditional_siblings",choices),("sequential",choices[choices.sequential])]:
        for role in ("selected_adaptive","selected_including_fixed"):
            g = panel[panel.role.eq(role)&panel.entry_status.eq(1)].sort_values("entry_id").copy()
            g["utc_block"] = (g.decision_ns//10**9%86400)//(3600*6)
            groups = list(g.groupby(["date","side","entry_mode","utc_block"]).indices.values())
            arms = g.policy_id.to_numpy()
            for seed in range(101):
                choice = arms.copy()
                if seed:
                    rng = np.random.default_rng(457 + seed)
                    for idx in groups:
                        choice[idx] = rng.permutation(arms[idx])
                action = data.reindex(pd.MultiIndex.from_arrays([g.entry_id,choice]))
                if action.status.isna().any():
                    raise ValueError("Invalid permuted arm")
                payoff = action.net.where(action.status.eq(1)).to_numpy()
                if seed==0:
                    actual = payoff
                shared = np.isfinite(actual)&np.isfinite(payoff)
                output.append((kind,role,seed,len(g),int((choice!=arms).sum()),int((~np.isfinite(payoff)).sum()),
                    np.nansum(payoff),int(shared.sum()),(actual[shared]-payoff[shared]).sum()))
    return pd.DataFrame(output,columns=["cohort","role","seed","filled_entries","changed","unknown_after_fill",
        "known_pnl","common_known","original_minus_permutation_common"])


def run(root):
    root = Path(root)
    out = root/"learning"
    out.mkdir(exist_ok=False)
    receipt = json.loads((root/"receipt.json").read_text(encoding="utf-8"))
    if receipt["status"]!="OUTCOMES_BUILT":
        raise ValueError("Build is not complete")
    days = sorted(receipt["dates"])
    counts = {r["date"]:r["origins"] for r in receipt["days"]}
    if set(counts)!=set(days):
        raise ValueError("Checkpoint dates missing from receipt")
    train_d = [d for d in days if d < "2026-02-01"]
    sel_d = [d for d in days if "2026-02-01" <= d < "2026-03-01"]
    eval_d = [d for d in days if "2026-03-01" <= d < "2026-05-01"]
    if not train_d or not sel_d or not eval_d:
        raise ValueError("Expected three chronologically ordered development partitions")
    ids = sorted(pd.read_parquet(root/"policies.parquet").policy_id.astype(int).tolist())
    if ids!=list(range(len(ids))):
        raise ValueError("Controller ids must be dense in manifest order")
    bundle = fit_bundle(get_entries(root,train_d),read_outcomes(root,train_d),ids)
    pick_families(bundle,get_entries(root,sel_d),read_outcomes(root,sel_d))
    joblib.dump(bundle,out/"model.joblib",compress=3)
    e = get_entries(root,eval_d)
    decisions, estimated = predict_choices(bundle,e)
    decisions.to_parquet(out/"decisions.parquet",index=False)
    freeze = {k:v for k,v in bundle.items() if k not in ("means","models")}
    freeze.update(model_sha256=digest(out/"model.joblib"),decisions_sha256=digest(out/"decisions.parquet"),
        source_sha256=digest(__file__),frozen_ns=time.time_ns(),evaluation_dates=eval_d,
        selected_family_features={k:m[1] for k,m in bundle["models"].items()})
    (out/"freeze.json").write_text(json.dumps(freeze,indent=2),encoding="utf-8")
    # Evaluation labels first opened here, after all choices and their hashes exist on disk.
    outcomes = read_outcomes(root,eval_d)
    ledger = _join(decisions,outcomes)
    ledger.to_parquet(out/"ledger.parquet",index=False)
    summary, daily, intervals = evaluate(ledger,{d:counts[d] for d in eval_d})
    summary.to_csv(out/"summary.csv",index=False)
    daily.to_csv(out/"daily.csv",index=False)
    intervals.to_csv(out/"day_intervals.csv",index=False)
    prior = json.loads((root/"config.json").read_text(encoding="utf-8"))["prior_nine_dates"]
    buckets = {"all":eval_d,"prior_nine":[d for d in eval_d if d in prior],"other_days":[d for d in eval_d if d not in prior]}
    alternative_benchmarks(ledger,outcomes,pd.read_parquet(root/"policies.parquet"),buckets).to_csv(out/"paired_benchmarks.csv",index=False)
    permutation_control(decisions,outcomes).to_csv(out/"matched_control.csv",index=False)
    # Calibration and policy-delta prediction use exactly the same complete held-out fills.
    common, y = common_matrix(e,outcomes,ids)
    indices = e.reset_index().set_index("entry_id").loc[common.entry_id,"index"].to_numpy()
    preds = {"train_mean":np.broadcast_to(bundle["means"],y.shape)}
    preds.update({k:v[indices] for k,v in estimated.items()})
    diagnostics = []
    for name,p in preds.items():
        for j,channel in enumerate(CHANNELS):
            err = ((p[:,:,j]-y[:,:,j])**2).mean(axis=1)
            diagnostics.append((name,channel,len(common),err.mean(),mean_by_day(common,err),
                p[:,:,j].mean(),y[:,:,j].mean()))
    pd.DataFrame(diagnostics,columns=["model","target","complete_fills","mse_or_brier",
        "day_equal_mse_or_brier","mean_prediction","mean_outcome"]).to_csv(out/"prediction_quality.csv",index=False)
    print(summary[summary.role.isin(["hard","global_selection","selected_adaptive","selected_including_fixed"])]
          .to_string(index=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    run(parser.parse_args().directory)
