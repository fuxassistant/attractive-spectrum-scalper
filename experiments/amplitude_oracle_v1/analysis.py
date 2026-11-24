"""Summarize the hindsight menu and probe its onset from observations at the origin."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits


OID = "origin_id"
PID = "plan_id"
TARGETS = ("strict", "favorable")


def _save(frame, out, name):
    frame.to_csv(out / (name + ".csv"), index=False)


def _load_outcomes(path, plans):
    columns = pq.ParquetFile(path).schema_arrow.names
    keys = [OID, PID, "status", "net", "mae", "mfe", "giveback", "hold_s", "risk_unit", "strict_ok", "favorable_ok"]
    keys += [k for k in columns if k.startswith("strict_") and k.endswith("_ok") and k not in keys]
    d = pd.read_parquet(path, columns=keys)
    if d.duplicated([OID, PID]).any() or not d[PID].isin(plans[PID]).all():
        raise ValueError("Outcomes must have unique origin/plan keys from the declared menu")
    if not d.status.isin([0, 1, 2, 3]).all():
        raise ValueError("Unknown outcome status code")
    d["filled"] = d.status.eq(1)
    d["unknown"] = d.status.eq(2)
    if d.loc[d.filled, ["strict_ok", "favorable_ok", "net", "mae", "mfe", "giveback", "hold_s"]].isna().any().any():
        raise ValueError("Complete fills require labels, money and risk measurements")
    for t in TARGETS:
        d[t + "_ok"] = d.filled & d[t + "_ok"].fillna(False).astype(bool)
    if (d.strict_ok & ~d.favorable_ok).any():
        raise ValueError("Strict success must satisfy the relaxed favorable measure")
    d["completed_net"] = d.net.where(d.filled)
    # Flat after an expired or skipped entry contributes zero. Missing support stays unknown.
    d["opportunity_net"] = d.completed_net.where(d.filled, 0.).mask(d.unknown)
    return d


def _episodes(origins, plans, outcomes):
    totals = outcomes.groupby(OID).agg(
        plans_seen=(PID, "size"), fills=("filled", "sum"), unknowns=("unknown", "sum"),
        strict_hits=("strict_ok", "sum"), favorable_hits=("favorable_ok", "sum"),
        best_known_net=("completed_net", "max"), worst_known_net=("completed_net", "min"),
    )
    e = origins.join(totals, on=OID)
    for k in ["plans_seen", "fills", "unknowns", "strict_hits", "favorable_hits"]:
        e[k] = e[k].fillna(0).astype(int)
    e["complete_menu"] = e.eligible & e.plans_seen.eq(len(plans)) & e.unknowns.eq(0)
    e["oracle_net_with_wait"] = e.best_known_net.fillna(0).clip(lower=0).where(e.complete_menu)
    for t in TARGETS:
        # A witnessed success remains true even with an unknown sibling. Negative requires completeness.
        ok = e[t + "_hits"].gt(0)
        e[t + "_label"] = ok.astype("boolean").where(e.eligible & (e.complete_menu | ok))
        e[t + "_state"] = np.select(
            [~e.eligible, ok & e.complete_menu, ok, ~e.complete_menu, e.fills.eq(0)],
            ["INELIGIBLE", "AVAILABLE", "AVAILABLE_PARTIAL", "UNKNOWN", "NO_EXECUTED_PLAN"],
            default="NO_QUALIFYING_PLAN",
        )
    return e


def _prevalence(e, groups):
    rows = []
    for key, part in e.groupby(groups, observed=True, dropna=False, sort=True):
        row = dict(zip(groups, key if isinstance(key, tuple) else (key,)))
        eligible = part.loc[part.eligible]
        row.update(origins=len(part), eligible=len(eligible), complete=int(part.complete_menu.sum()),
                   days=part.date.nunique())
        for t in TARGETS:
            label = eligible[t + "_label"]
            proven = int(label.fillna(False).sum())
            unresolved = int(label.isna().sum())
            row.update({t + "_positive":proven, t + "_unknown":unresolved,
                        t + "_lower":proven / len(eligible) if len(eligible) else np.nan,
                        t + "_upper":(proven + unresolved) / len(eligible) if len(eligible) else np.nan,
                        t + "_complete_rate": eligible.loc[eligible.complete_menu, t + "_label"].mean()})
        rows.append(row)
    return pd.DataFrame(rows)


def _segments(e, stride_s):
    rows = []
    for (date, scale), part in e.sort_values("decision_ns").groupby(["date", "lookback_s"]):
        # A missing grid origin, date boundary or unknown result interrupts the observed run.
        times = part.decision_ns.to_numpy(dtype=np.int64)
        steps = np.diff(times)
        if np.any(steps <= 0):
            raise ValueError("Duplicate or reversed decision clocks for a date and scale")
        stride = int(stride_s * 1e9)
        for t in TARGETS:
            ok = part[t + "_label"].fillna(False).to_numpy(dtype=bool)
            starts = np.flatnonzero(ok & np.r_[True, (~ok[:-1]) | (steps != stride)])
            ends = np.flatnonzero(ok & np.r_[(~ok[1:]) | (steps != stride), True])
            for i, j in zip(starts, ends, strict=True):
                rows.append((date, part.split.iloc[0], scale, t, int(times[i]), int(times[j]),
                             j - i + 1, (times[j] - times[i]) / 1e9, stride / 1e9,
                             int(part.complete_menu.iloc[i:j + 1].sum())))
    return pd.DataFrame(rows, columns=["date","split","lookback_s","target","first_origin_ns",
                         "last_origin_ns","n_starts","observed_span_s","grid_s","complete_starts"])


def _menu_control(d, e, plans):
    # Same completely observed origins for every k and seed. No missing-menu selection advantage.
    index = e.loc[e.complete_menu, [OID, "split"]].set_index(OID)
    d = d[d[OID].isin(index.index)]
    rows = []
    k_values = sorted({1, min(4, len(plans)), max(1, len(plans)//2), len(plans)})
    for t in TARGETS:
        wins = d.loc[d[t + "_ok"], [OID, PID]]
        for seed in range(8):
            order = np.random.default_rng(7211 + seed).permutation(plans[PID].sort_values().to_numpy())
            rank = pd.Series(np.arange(1, len(order)+1), index=order)
            first = wins[PID].map(rank).groupby(wins[OID]).min().reindex(index.index)
            for k in k_values:
                if k == len(plans) and seed:
                    continue
                for split, val in first.le(k).groupby(index.split):
                    rows.append((split, t, seed, k, len(val), val.mean()))
    return pd.DataFrame(rows, columns=["split","target","seed","menu_size","complete_origins","fraction_available"])


def _timer_pairs(d, plans):
    keys = ["side","entry_mode","zone_fraction","target_fraction","stop_fraction","horizon_s"]
    if not set(keys + ["grace_s", "extra_adverse"]).issubset(plans):
        return pd.DataFrame(columns=["split","hard_id","timer_id","pairs"])
    hard = plans[plans.grace_s.eq(0)]
    timer = plans[plans.grace_s.gt(0)]
    if hard.duplicated(keys).any():
        raise ValueError("Ambiguous hard-stop comparator")
    pairs = timer.merge(hard[keys+[PID]].rename(columns={PID:"hard_id"}), on=keys, how="inner")
    rows = []
    by_plan = d.groupby(PID, sort=False).indices
    for plan in pairs.to_dict("records"):
        if plan[PID] not in by_plan or plan["hard_id"] not in by_plan:
            continue
        timer_rows = d.iloc[by_plan[plan[PID]]].set_index(OID)
        hard_rows = d.iloc[by_plan[plan["hard_id"]]].set_index(OID)
        cols = ["status","net","mae","strict_ok","favorable_ok"]
        joined = timer_rows[cols+["split","date"]].join(hard_rows[cols], how="inner", rsuffix="_hard")
        for split, group in joined.groupby("split", sort=False):
            p = group[group.status.eq(1) & group.status_hard.eq(1)]
            delta = p.net - p.net_hard
            rows.append(dict(split=split, hard_id=plan["hard_id"], timer_id=plan[PID],
                origins=len(group), both_filled=len(p), days=p.date.nunique(), status_disagree=int(group.status.ne(group.status_hard).sum()),
                mean_delta_net=delta.mean(), median_delta_net=delta.median(), p05_delta_net=delta.quantile(.05),
                mean_delta_mae=(p.mae-p.mae_hard).mean(), timer_net_q05=p.net.quantile(.05), hard_net_q05=p.net_hard.quantile(.05),
                strict_rescued=int((p.strict_ok & ~p.strict_ok_hard).sum()), strict_lost=int((~p.strict_ok & p.strict_ok_hard).sum()),
                favorable_rescued=int((p.favorable_ok & ~p.favorable_ok_hard).sum()), favorable_lost=int((~p.favorable_ok & p.favorable_ok_hard).sum())))
    return pd.DataFrame(rows)


def _probe(e, out):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    e = e.copy()
    seconds_utc = (e.decision_ns // 10**9) % 86400
    e["hour_sin"] = np.sin(2*np.pi*seconds_utc/86400)
    e["hour_cos"] = np.cos(2*np.pi*seconds_utc/86400)
    clock = ["hour_sin","hour_cos"]
    for col in sorted(c for c in e if c.startswith("minutes_from_slot_")):
        name = col + "_clip45"
        e[name] = e[col].clip(-45,45)
        clock.append(name)
    train_name = "train"
    train = e[e.complete_menu & e.split.eq(train_name)]
    shape = [c for c in ["iterations", "half_crossings", "low_visits", "high_visits",
                          "low_visit_age_s","high_visit_age_s","center_shift_frac","width_change_frac",
                          "low_shift_frac","high_shift_frac","outside_fraction","path_efficiency"]
             if c in e]
    base = ["lookback_s","width","position_frac","spread"]
    summary, daily, calibration = [], [], []
    for split, test in e[e.complete_menu & ~e.split.eq(train_name)].groupby("split"):
        if len(train) == 0 or train.date.max() >= test.date.min():
            continue
        for t in TARGETS:
            y = test[t + "_label"].astype(int).to_numpy()
            yt = train[t + "_label"].astype(int).to_numpy()
            variants = [("train_rate", []), ("geometry", base), ("geometry_clock", base+clock),
                        ("geometry_clock_iterations", base+clock+["iterations"]),
                        ("geometry_clock_history", base+clock+shape)]
            for name, cols in variants:
                if not cols:
                    pr = np.repeat(yt.mean(), len(test))
                    ptrain = np.repeat(yt.mean(), len(train))
                else:
                    if train.date.nunique() < 4 or np.unique(yt).size < 2 or min(np.bincount(yt)) < 25:
                        continue
                    model = make_pipeline(SimpleImputer(strategy="median",add_indicator=True),
                        HistGradientBoostingClassifier(max_iter=55, max_leaf_nodes=7, min_samples_leaf=40,
                            learning_rate=.06, l2_regularization=2., early_stopping=False, random_state=711))
                    with threadpool_limits(limits=2):
                        model.fit(train[cols], yt)
                        pr = model.predict_proba(test[cols])[:,1]
                        ptrain = model.predict_proba(train[cols])[:,1]
                threshold = float(np.quantile(ptrain, .75))
                selected = pr >= threshold
                prediction = pd.DataFrame({"date":test.date.to_numpy(), "y":y, "p":pr, "select":selected})
                for date, part in prediction.groupby("date"):
                    daily.append((split,t,name,date,len(part),part.y.mean(),((part.y-part.p)**2).mean(),
                                  int(part.select.sum()), part.loc[part.select,"y"].mean()))
                cuts = np.unique(np.quantile(ptrain, [.25,.5,.75]))
                for bucket, p in prediction.groupby(np.searchsorted(cuts, pr, side="right")):
                    calibration.append((split,t,name,int(bucket),len(p),p.date.nunique(),p.p.mean(),p.y.mean()))
                # Retrospective diagnostic: distinguishes predicting participation from ranking
                # the quality of opportunities on occasions where at least one plan really filled.
                any_fill = test.fills.gt(0).to_numpy()
                filled_auc = roc_auc_score(y[any_fill],pr[any_fill]) if np.unique(y[any_fill]).size==2 else np.nan
                summary.append(dict(split=split,target=t,model=name,features=",".join(cols),train_n=len(train),
                    test_n=len(test),days=test.date.nunique(),prevalence=y.mean(),brier=brier_score_loss(y,pr),
                    auc=roc_auc_score(y,pr) if len(np.unique(y))>1 else np.nan,
                    avg_precision=average_precision_score(y,pr) if y.sum() else np.nan,
                    threshold_train_q75=threshold,selected=int(selected.sum()),coverage=selected.mean(),
                    selected_prevalence=y[selected].mean() if selected.any() else np.nan,
                    any_fill_fraction=any_fill.mean(),selected_any_fill_fraction=any_fill[selected].mean() if selected.any() else np.nan,
                    retrospective_any_fill_auc=filled_auc))
    _save(pd.DataFrame(summary) if summary else pd.DataFrame(columns=["split","target","model"]),out,"onset_probe")
    by_day = pd.DataFrame(daily,columns=["split","target","model","date","n","prevalence","brier","selected","selected_prevalence"])
    _save(by_day,out,"onset_by_day")
    gains = []
    for (split, target), part in by_day.groupby(["split","target"]):
        wide = part.pivot(index="date", columns="model", values="brier")
        if "geometry_clock" not in wide:
            continue
        for candidate in ["train_rate","geometry","geometry_clock_iterations","geometry_clock_history"]:
            delta = (wide.geometry_clock - wide[candidate]).dropna().to_numpy()
            if not len(delta):
                continue
            rng = np.random.default_rng(20261118)
            means = rng.choice(delta, size=(2000,len(delta)), replace=True).mean(axis=1)
            gains.append((split,target,candidate,len(delta),delta.mean(),np.quantile(means,.025),
                          np.quantile(means,.975),int((delta>0).sum())))
    _save(pd.DataFrame(gains,columns=["split","target","candidate","days","mean_day_brier_gain_vs_geometry_clock",
                                      "day_boot_q025","day_boot_q975","days_better"]),out,"onset_paired_day_gain")
    _save(pd.DataFrame(calibration,columns=["split","target","model","train_quartile_bin","n","days","mean_prediction","observed_rate"]),out,"onset_calibration")


def _fixed_reference(e, d, plans, cfg):
    """Use a fixed common clock so all accepted potential positions expire before the next question."""
    scales = sorted(e.lookback_s.unique())
    scale = scales[len(scales)//2]
    spacing = int(np.ceil((cfg["entry_ttl_s"] + plans.horizon_s.max() + cfg["latency_ms"]/1000)
                          / cfg["stride_s"])) * cfg["stride_s"]
    clock = e.loc[e.lookback_s.eq(scale), [OID,"date","split","eligible","decision_ns"]].copy()
    start = pd.to_datetime(clock.date + " " + cfg["start_utc"], utc=True).astype("int64")
    clock = clock[(clock.decision_ns - start).mod(spacing * 10**9).eq(0)]
    rows = []
    short = plans.loc[(plans.grace_s == 0) & (plans.side == -1)].sort_values(
        ["zone_fraction","entry_mode","target_fraction","stop_fraction","horizon_s"])
    if short.empty:
        return pd.DataFrame()
    fixed = short.iloc[0]
    keys = ["zone_fraction","entry_mode","target_fraction","stop_fraction","horizon_s","grace_s","extra_adverse"]
    mirror_pair = plans[plans[keys].eq(fixed[keys]).all(axis=1)]
    for split, g in clock.groupby("split"):
        rows.append(dict(split=split,plan_id="WAIT",lookback_s=scale,spacing_s=spacing,
                         origins=len(g), days=g.date.nunique(), fills=0,unknown=0,
                         known_net_sum=0., complete_account=True))
        for pid in mirror_pair[PID]:
            c = g.merge(d.loc[d[PID].eq(pid), [OID,"status","opportunity_net"]], on=OID, how="left")
            unknown = c.eligible & (c.status.isna() | c.status.eq(2))
            rows.append(dict(split=split,plan_id=pid,lookback_s=scale,spacing_s=spacing,
                origins=len(g),days=g.date.nunique(), fills=int(c.status.eq(1).sum()),
                unknown=int(unknown.sum()),known_net_sum=c.opportunity_net.sum(),complete_account=not unknown.any()))
    return pd.DataFrame(rows)


def analyze(outdir):
    root = Path(outdir)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    origins = pd.read_parquet(root/"origins.parquet")
    plans = pd.read_parquet(root/"plans.parquet")
    if origins[OID].duplicated().any() or plans[PID].duplicated().any() or plans.empty:
        raise ValueError("Expected unique origins and a nonempty frozen menu")
    d = _load_outcomes(root/"outcomes.parquet", plans)
    if not d[OID].isin(origins[OID]).all():
        raise ValueError("Found outcome without declared origin")
    e = _episodes(origins,plans,d)
    e.to_parquet(out/"episode_labels.parquet",index=False)
    _save(_prevalence(e, ["split","lookback_s"]),out,"prevalence")
    sensitivity = e.loc[e.complete_menu].groupby(
        ["split","lookback_s","strict_label","favorable_label"],observed=True).size().rename("origins").reset_index()
    _save(sensitivity,out,"sensitivity_per_origin")
    train = e[e.split.eq("train") & e.eligible]
    cuts = np.unique(train.width.dropna().quantile([1/3,2/3]).to_numpy())
    e["width_bin"] = np.searchsorted(cuts, e.width, side="right")
    e["iteration_bin"] = e.iterations.clip(upper=3)
    _save(_prevalence(e, ["split","lookback_s","iteration_bin","width_bin"]),out,"episode_quality")
    _save(_segments(e,cfg["stride_s"]),out,"segments")
    _save(_menu_control(d,e,plans),out,"menu_sensitivity")
    d = d.join(origins.set_index(OID)[["date","split"]],on=OID)
    ps = d.groupby(["split",PID]).agg(
        origins=(OID,"size"), fills=("filled","sum"), unknown=("unknown","sum"), days=("date","nunique"),
        strict_hits=("strict_ok","sum"), favorable_hits=("favorable_ok","sum"),
        mean_known_payout_per_origin=("opportunity_net","mean"),mean_net_fill=("completed_net","mean"),
        fill_q05_net=("completed_net",lambda x:x.quantile(.05)),
        fill_median_hold_s=("hold_s",lambda x:x.where(d.loc[x.index,"filled"]).median()),
    ).reset_index().merge(plans,on=PID,validate="many_to_one")
    _save(ps,out,"plan_summary")
    filled = d[d.filled].copy()
    filled["classification"] = np.select([filled.strict_ok,filled.favorable_ok],["STRICT","FAVORABLE_ONLY"],default="NEITHER")
    strictness = filled.groupby(["split","classification"]).agg(n=(PID,"size"),distinct_origins=(OID,"nunique"),
        median_net=("net","median"),median_mae=("mae","median"),median_giveback=("giveback","median"),
        median_mfe=("mfe","median"),median_hold_s=("hold_s","median"),
        hold_q10_s=("hold_s",lambda x:x.quantile(.10)),hold_q90_s=("hold_s",lambda x:x.quantile(.90))).reset_index()
    _save(strictness,out,"strictness")
    reason_cols = [c for c in d if c.startswith("strict_") and c.endswith("_ok") and c!="strict_ok"]
    only = filled[filled.classification.eq("FAVORABLE_ONLY")].copy()
    if not reason_cols:
        rule = cfg["strict"]
        r = only.risk_unit.round(8)
        only["strict_net_ok"] = only.net.round(8).ge((rule["min_net_R"]*r).round(8))
        only["strict_mae_ok"] = only.mae.round(8).le((rule["max_mae_R"]*r).round(8))
        only["strict_giveback_ok"] = only.giveback.round(8).le((rule["max_giveback_R"]*r).round(8))
        reason_cols = ["strict_net_ok","strict_mae_ok","strict_giveback_ok"]
    failures = only[["split"]].copy()
    for c in reason_cols:
        failures[c + "_failed"] = only[c].eq(False).astype(int)
    _save(failures.groupby("split").sum().reset_index(),out,"favorable_only_failed_components")
    _save(_timer_pairs(d,plans),out,"timer_pairs")
    _save(_fixed_reference(e,d,plans,cfg),out,"fixed_grid_reference")
    by_horizon = []
    for horizon, menu in plans.groupby("horizon_s"):
        partial = _episodes(origins,menu,d[d[PID].isin(menu[PID])])
        by_horizon.append(_prevalence(partial,["split","lookback_s"]).assign(horizon_s=horizon,menu_size=len(menu)))
    _save(pd.concat(by_horizon,ignore_index=True),out,"by_horizon")
    _probe(e,out)
    summary = dict(origins=len(e),plan_count=len(plans),outcomes=len(d),days=int(e.date.nunique()),
        complete_menus=int(e.complete_menu.sum()),eligible_origins=int(e.eligible.sum()),
        width_terciles_train=cuts.tolist(), day_counts=e.groupby("split").date.nunique().to_dict(),
        interpretation="Hindsight opportunity envelope. Rates bound unresolved origins. Consecutive runs join adjacent positive grid starts only; their elapsed span is not holding time or independent trades. Controls use equal menus on complete origins. Plan payoffs and onset labels overlap across times and scales; none is a sequential account.")
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("outdir",type=Path)
    print(analyze(parser.parse_args().outdir))
