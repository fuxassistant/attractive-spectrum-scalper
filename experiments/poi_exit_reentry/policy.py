"""Policy interventions at a shadow observation of the old close, in native USD/oz."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from experiments.poi_route_risk.prepare import NS, clock

OUT = Path("research_results/poi_exit_reentry")
ACTIONS = ("close","hold","reverse","add")
HORIZONS = (5,15,30,60)
LABELS = ["entry_px","terminal_cash","held_terminal","held_mae","mae","pre_fill_held_mae",
          "entry_size","terminal_size"]
FEATURES = ["side","width","planned_risk","g_reward","g_rr","g_range60","x_duration","x_parent_R",
            "is_timer","is_target","x_zone_offset","x_target_remaining","x_spread","x_vwap_gap60",
            "x_vwap_gap300","x_vwap_gap1800","x_vwap_gaplon","x_vol300","x_vol1800","x_move15",
            "x_move60","x_move300","x_dir50","x_dir100","x_dir200","x_dir500","x_idle50","x_idle500"]


def action_values(f):
    """Increment from the old executable liquidation quote, with retained old inventory."""
    v = pd.DataFrame(index=f.index)
    delayed = (f.o_entry_px-f.exit_px)*f.side
    v["close_inc"],v["close_risk"] = delayed,f.o_pre_fill_held_mae
    v["hold_inc"],v["hold_risk"] = f.s_held_terminal,f.s_held_mae
    v["reverse_inc"] = delayed+f.o_terminal_cash
    v["reverse_risk"] = np.maximum(f.o_pre_fill_held_mae, f.o_mae-delayed)
    v["add_inc"] = f.s_held_terminal+f.s_terminal_cash
    basis = (f.s_entry_px-f.exit_px)*f.side
    v["add_risk"] = np.maximum(f.s_held_mae,2*f.s_mae-basis)
    # Priority IOC at the visible best: if only one lot is offered, reverse reduces to liquidation.
    v["reverse_l1"] = np.where(f.o_entry_size>=2,v.reverse_inc,np.where(f.o_entry_size==1,delayed,np.nan))
    # Two retained units must both be sold/bought back. No invented deeper fill.
    v["add_l1"] = v.add_inc.where(f.s_terminal_size>=2)
    v["close_l1"],v["hold_l1"] = v.close_inc,v.hold_inc
    return v


def account(rows,actions,horizon):
    """Use the parent entry schedule. An extension can displace a later original trade."""
    accepted = np.zeros(len(rows),bool)
    until = -1
    for i,(when,exit_time,act) in enumerate(zip(rows.decision_ns,rows.exit_ns,actions)):
        if when>=until:
            accepted[i] = True
            until = exit_time+NS
            if act!="close":
                until += horizon*60*NS
    return accepted


def ci(x,dates):
    by_day = pd.DataFrame(dict(x=np.asarray(x),d=np.asarray(dates))).groupby("d").x.agg(["sum","count"])
    draws = np.random.default_rng(9356).integers(len(by_day),size=(1500,len(by_day)))
    den = by_day["count"].to_numpy()[draws].sum(axis=1)
    if np.all(den==0):
        return np.nan,np.nan
    means = by_day["sum"].to_numpy()[draws].sum(axis=1)[den>0]/den[den>0]
    return tuple(np.quantile(means,[.025,.975]))


def ledger(g,actions,h):
    acts = np.asarray(actions,dtype=object).copy()
    acts[~g.can_extend.to_numpy()] = "close"
    accepted = account(g,acts,h)
    chosen = np.array([ACTIONS.index(a) for a in acts])
    def pick(metric):
        return g[[f"{a}_{metric}" for a in ACTIONS]].to_numpy()[np.arange(len(g)),chosen]
    inc,mae,l1 = (pick(k) for k in ("inc","risk","l1"))
    m = g[["origin_id","date","decision_ns","exit_ns","side","exit_kind","parent_cash",
           "planned_risk","s_terminal_size","o_entry_size","hold_inc","s_terminal_cash"]].copy()
    m["action"],m["accepted"] = acts,accepted
    m["extension_mae"] = np.where(accepted,mae,np.nan)
    m["inc"] = np.where(accepted,inc,np.nan)
    m["trade_total"] = np.where(accepted,g.parent_cash+inc,0.)
    m["l1_trade_total"] = np.where(accepted,g.parent_cash+l1,0.)
    m["vs_original"] = m.trade_total-g.parent_cash
    m["vs_delayed"] = m.trade_total-(g.parent_cash+g.close_inc)
    return m


def summary(m):
    kept = m.accepted
    took = kept & m.action.ne("close")
    add = kept & m.action.eq("add")
    flip = kept & m.action.eq("reverse")
    rel = m.vs_delayed/m.planned_risk
    lo,hi = ci(rel,m.date)
    known = m.trade_total.notna()
    avg_risk = m.extension_mae[kept].dropna()
    equity = np.r_[0,np.cumsum(m.trade_total[known])]
    return dict(origins=len(m),admitted=int(kept.sum()),displaced=int((~kept).sum()),
                displaced_original_cash=m.parent_cash[~kept].sum(),extensions=int(took.sum()),
                hold=int((kept & m.action.eq("hold")).sum()),reverse=int(flip.sum()),add=int(add.sum()),
                known=int((known&kept).sum()),unknown=int((~known&kept).sum()),
                known_total_cash=m.trade_total.sum(),sum_vs_original=m.vs_original.sum(),
                sum_vs_delayed=m.vs_delayed.sum(),common_vs_delayed=int(rel.notna().sum()),
                mean_vs_delayed_R=rel.mean(),ci_lo_R=lo,ci_hi_R=hi,
                p90_open_MAE=avg_risk.quantile(.9) if len(avg_risk) else np.nan,
                max_open_MAE=avg_risk.max() if len(avg_risk) else np.nan,
                closed_drawdown=(np.maximum.accumulate(equity)-equity).max(),
                l1_known=int((kept&m.l1_trade_total.notna()).sum()),l1_unknown=int((kept&m.l1_trade_total.isna()).sum()),
                l1_cash_known=m.l1_trade_total.sum(),qty1_reverse_cancels=int((flip & m.o_entry_size.eq(1)).sum()),
                add_terminal_small=int((add & m.s_terminal_size.eq(1)).sum()))


def fit(g,features):
    train = g.split.eq("train") & g.can_extend
    future = g.split.ne("train")
    fits = {}
    scores = []
    for action in ACTIONS[1:]:
        # Higher score means larger expected cash improvement, net of the penalty on adverse excursion.
        upside = g[action+"_inc"]-g.close_inc
        extra_risk = g[action+"_risk"]-g.close_risk
        utility = (upside-.10*extra_risk)/g.planned_risk
        ok = train & utility.notna()
        mdl = HistGradientBoostingRegressor(max_iter=24,learning_rate=.09,max_leaf_nodes=7,
                        min_samples_leaf=90,l2_regularization=1.,early_stopping=False,random_state=811)
        mdl.fit(g.loc[ok,features],utility[ok])
        scores.append(mdl.predict(g.loc[future,features]))
        fits[action] = mdl
    scores = np.stack(scores,axis=1)
    pred = g[future].copy()
    pred["best_score"] = scores.max(axis=1)
    pred["best_action"] = np.array(ACTIONS[1:])[scores.argmax(axis=1)]
    return pred,fits


def choose(g,threshold):
    return np.where(g.best_score>=threshold,g.best_action,"close")


def exit_breakdown(test,h):
    """Each previous exit is a diagnostic query; no portfolio sums across overlapping queries."""
    records = []
    tested = test[test.can_extend].copy()
    tested["parent_outcome"] = np.select([tested.parent_cash>1e-8,tested.parent_cash< -1e-8],
                                         ["profit","loss"],default="flat")
    for prior,cohort in tested.groupby("parent_outcome"):
        for a in ACTIONS:
            gain = cohort[a+"_inc"]
            over_close = gain-cohort.close_inc
            avg_risk = cohort[a+"_risk"].where(gain.notna())
            known = over_close.notna()
            lo,hi = ci(over_close/cohort.planned_risk,cohort.date)
            records.append(dict(prior=prior,h=h,action=a,origins=len(cohort),known_delayed_pair=known.sum(),
                      mean_vs_delayed=over_close.mean(),p_beats_delayed=(over_close[known]>1e-8).mean(),
                      mean_vs_original=gain.mean(),p_profit_total=(cohort.parent_cash[known]+gain[known]>1e-8).mean(),
                      mean_mae=avg_risk.mean(),p90_mae=avg_risk.quantile(.9),
                      mean_vs_delayed_R=(over_close/cohort.planned_risk).mean(),ci_lo_R=lo,ci_hi_R=hi))
        # Both portfolios hold one unit of same-direction exposure after the fresh order.
        # In the normalized ADD control the original and the later leg each have half size.
        add_versus_hold = cohort.add_inc-cohort.hold_inc
        unit_matched = .5*cohort.add_inc-cohort.hold_inc
        k = add_versus_hold.notna()
        assert np.allclose(add_versus_hold[k],cohort.s_terminal_cash[k])
        add_lo,add_hi = ci(add_versus_hold,cohort.date)
        rate_lo,rate_hi = ci((add_versus_hold>1e-8).where(k).astype(float),cohort.date)
        records.append(dict(prior=prior,h=h,action="second_unit_vs_hold",origins=len(cohort),
                            pair_known=k.sum(),mean_second_unit=add_versus_hold.mean(),
                            p_add_beats_hold=(add_versus_hold[k]>1e-8).mean(),equal_units_mean_delta=unit_matched.mean(),
                            mean_ci_lo=add_lo,mean_ci_hi=add_hi,p_ci_lo=rate_lo,p_ci_hi=rate_hi,
                            median_held_mae=cohort.hold_risk[k].median(),median_double_mae=cohort.add_risk[k].median()))
    return records


def horizon_data(origins,outcomes,h):
    f = origins.copy()
    paths = outcomes[outcomes.horizon_min==h]
    for direction,prefix in [("same","s_"),("opposite","o_")]:
        p = paths.loc[paths.direction==direction,["origin_id",*LABELS]].set_index("origin_id")
        f = f.join(p.add_prefix(prefix),on="origin_id",validate="one_to_one")
    f["can_extend"] = f.exit_ns+(h*60+1)*NS<f.ny_close
    return f.join(action_values(f))


def quarantine_schedule(scheduled,g,actions,h,metric):
    observed = g.copy()
    observed["planned_action"] = np.where(g.can_extend,actions,"close")
    merged = scheduled.merge(observed[["decision_ns","exit_ns","planned_action","parent_cash","ny_close",
                                        *[a+"_"+metric for a in ACTIONS]]],on="decision_ns",how="left",
                             validate="one_to_one").sort_values("decision_ns")
    totals,states = [],[]
    until = -1
    for row in merged.itertuples(index=False):
        if row.decision_ns<until:
            states.append("displaced")
            totals.append(0.)
            continue
        if pd.isna(row.exit_ns):
            until = clock(row.date,"17:00","America/New_York")
            states.append("unknown_parent")
            totals.append(np.nan)
            continue
        cash = getattr(row,row.planned_action+"_"+metric)
        if not np.isfinite(cash):
            until = row.ny_close
            states.append("unknown_branch")
            totals.append(np.nan)
            continue
        until = row.exit_ns+NS+(0 if row.planned_action=="close" else h*60*NS)
        states.append("resolved")
        totals.append(cash+row.parent_cash)
    return np.asarray(totals),np.asarray(states)


def run():
    origins = pd.read_parquet(OUT/"origins.parquet")
    outcomes = pd.read_parquet(OUT/"replay.parquet",columns=["origin_id","horizon_min","direction",*LABELS])
    origins["ny_close"] = origins.date.map({d:clock(d,"17:00","America/New_York") for d in origins.date.unique()})
    origins["is_target"] = origins.exit_kind.eq("target").astype(int)
    origins["is_timer"] = origins.exit_kind.eq("timer").astype(int)
    by_h = {}
    cal_reports,test_reports,selected_ledgers,model_fits = [],[],[],{}
    breakdown = []
    strict = None
    favorable = None
    best_strict,best_fav = 0.,-np.inf
    for h in HORIZONS:
        frame = horizon_data(origins,outcomes,h)
        pred,model_fits[h] = fit(frame,FEATURES)
        dev = pred[pred.cal_joint_favorable].sort_values("decision_ns")
        test = pred[pred.joint_favorable].sort_values("decision_ns")
        assert dev.split.eq("cal").all() and test.split.eq("test").all()
        by_h[h] = test
        breakdown.extend(exit_breakdown(test,h))
        # Thresholds and horizon fixed from calibration before grading the primary later cohort.
        for threshold in (0.,.05,.15,.30):
            stats = summary(ledger(dev,choose(dev,threshold),h))
            cal_reports.append(dict(rule="strict_trial",h=h,threshold=threshold,**stats))
            if stats["extensions"]>=20 and stats["ci_lo_R"]>0 and stats["mean_vs_delayed_R"]>best_strict:
                strict,best_strict = (h,threshold),stats["mean_vs_delayed_R"]
        threshold = dev.loc[dev.can_extend,"best_score"].quantile(.75)
        stats = summary(ledger(dev,choose(dev,threshold),h))
        cal_reports.append(dict(rule="upper_quartile",h=h,threshold=threshold,**stats))
        if stats["extensions"]>=20 and stats["mean_vs_delayed_R"]>best_fav:
            favorable,best_fav = (h,threshold),stats["mean_vs_delayed_R"]
        for action in ACTIONS:
            m = ledger(test,np.full(len(test),action),h)
            test_reports.append(dict(rule=action,h=h,threshold=np.nan,**summary(m)))
            selected_ledgers.append(m.assign(rule=action,h=h))
        for action in ["reverse","add"]:
            acts = np.where(test.parent_cash<0,action,np.where(test.parent_cash>0,"hold","close"))
            m = ledger(test,acts,h)
            name = "loss_"+action+"_win_hold"
            test_reports.append(dict(rule=name,h=h,threshold=np.nan,**summary(m)))
            selected_ledgers.append(m.assign(rule=name,h=h))
    choices = {"strict":strict,"favorable":favorable}
    scheduled = pd.read_parquet("research_results/poi_route_risk/decisions.parquet").query(
            "policy=='joint_favorable'")[["date","decision_ns","g_risk","width"]].sort_values("decision_ns")
    capacity = []
    for name,params in choices.items():
        h,threshold = params if params else (5,np.inf)
        test = by_h[h]
        m = ledger(test,choose(test,threshold),h)
        for metric in ("inc","l1"):
            flat,_ = quarantine_schedule(scheduled,test,np.full(len(test),"close"),h,metric)
            pnl,states = quarantine_schedule(scheduled,test,choose(test,threshold),h,metric)
            delta = pnl-flat
            lo,hi = ci(delta/(scheduled.g_risk*scheduled.width).to_numpy(),scheduled.date)
            capacity.append(dict(rule=name,h=h,execution=metric,scheduled=len(states),
                            resolved=(states=="resolved").sum(),unknown_parent=(states=="unknown_parent").sum(),
                            unknown_branch=(states=="unknown_branch").sum(),displaced=(states=="displaced").sum(),
                            known_cash=np.nansum(pnl),common_vs_delayed=np.isfinite(delta).sum(),
                            delta_vs_delayed=np.nansum(delta),ci_lo_R=lo,ci_hi_R=hi))
        test_reports.append(dict(rule=name,h=h,threshold=threshold,**summary(m)))
        selected_ledgers.append(m.assign(rule=name,h=h))
        if name=="favorable":
            activate = choose(test,threshold)!="close"
            for a in ACTIONS[1:]:
                ref = ledger(test,np.where(activate,a,"close"),h)
                assert np.array_equal(ref.accepted,m.accepted)
                test_reports.append(dict(rule="matched_selector_"+a,h=h,threshold=threshold,**summary(ref)))
                selected_ledgers.append(ref.assign(rule="matched_selector_"+a,h=h))
    pd.DataFrame(cal_reports).to_csv(OUT/"policy_calibration.csv",index=False)
    pd.DataFrame(test_reports).to_csv(OUT/"policy.csv",index=False)
    pd.DataFrame(capacity).to_csv(OUT/"policy_capacity.csv",index=False)
    pd.DataFrame(breakdown).to_csv(OUT/"policy_by_parent_outcome.csv",index=False)
    all_ledgers = pd.concat(selected_ledgers,ignore_index=True)
    all_ledgers.to_parquet(OUT/"policy_ledger.parquet",index=False)
    with (OUT/"policy_contract.json").open("w",encoding="utf-8") as fp:
        json.dump(dict(choices=choices,features=FEATURES,risk_penalty=.10,
                       model="24 iterations, seven leaves; trained on all matured parent hypotheses",
                       admissions="one parent at a time, up to two units within its branch; reserve through timer+1s",
                       close="all four interventions suppress the original close and decide at its observed quote",
                       price="one-unit BBO, zero extra fee; L1 variant cancels missing reversal lot and censors unresolved ADD liquidation"),fp,indent=2)
    joblib.dump(model_fits,OUT/"policy_models.joblib",compress=3)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        run()
