"""Weekly past-only protection uplift and chronological controls at one constant unit."""
import hashlib
import json
import joblib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from paths import OUT, RUN, FEATURES, session_rule

SEED = 22726
WEEKS = 44


def forecast(d):
    predictions = np.full(len(d), np.nan)
    receipts = []
    diagnostics = []
    groups = {"entry":FEATURES[:3], "movement":["mark","peak_to_date","worst_to_date","change_5s"],
              "clock":["position_seconds","seconds_from_peak"],"spread":["spread"]}
    eligible = d.decision_ns.ge(0)
    latest = d[["exit_base", "exit_protect"]].max(axis=1)
    for fold, now in d.groupby("fold_id"):
        cut = now.signal_ns.min()
        past = d[eligible & d.fold_id.lt(fold) & latest.lt(cut)
                 & d.cash_base.notna() & d.cash_protect.notna()]
        idx = now.index[eligible.loc[now.index]]
        if len(past) >= 50 and len(idx):
            model = HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=5,
                     learning_rate=.05, min_samples_leaf=20, l2_regularization=2.,
                     early_stopping=False, random_state=SEED)
            model.fit(past[FEATURES], past.cash_protect - past.cash_base)
            predictions[idx] = model.predict(d.loc[idx,FEATURES])
            y = (d.cash_protect - d.cash_base).loc[idx].to_numpy()
            x = d.loc[idx,FEATURES].copy()
            rng = np.random.default_rng(SEED + int(fold))
            perm = rng.permutation(len(x))
            for label, cols in groups.items():
                altered = x.copy()
                altered[cols] = x[cols].to_numpy()[perm]
                perturbed = model.predict(altered)
                known = np.isfinite(y)
                err = (perturbed[known]-y[known])**2 - (predictions[idx][known]-y[known])**2
                diagnostics.append(dict(fold=fold,group=label,n_known=int(known.sum()),
                    shift=float(np.abs(perturbed[known]-predictions[idx][known]).sum()),
                    mse_change_sum=float(err.sum())))
            if fold == d.fold_id.max():
                joblib.dump(dict(model=model,features=FEATURES,first_signal_ns=int(cut),
                                 last_train_exit_ns=int(latest.loc[past.index].max())),
                            OUT/"last_fold_model.joblib")
        receipts.append(dict(fold=int(fold),cut_ns=int(cut),train_pairs=len(past),
                    last_train_exit_ns=int(latest.loc[past.index].max()) if len(past) else None,
                    eligible=len(idx),predicted=int(np.isfinite(predictions[idx]).sum())))
    return predictions, receipts, diagnostics


def ci_totals(weekly, rng):
    # Circular moving block resampling; never replace an unknown close with a dollar estimate.
    n = len(weekly)
    start = rng.integers(0,n,(5000,(n+3)//4))
    indices = ((start[:,:,None]+np.arange(4)) % n).reshape(5000,-1)[:,:n]
    return np.quantile(weekly[indices].sum(axis=1),[.025,.975]).round(2).tolist()


def main():
    d = pd.read_parquet(OUT / "paths.parquet")
    with threadpool_limits(limits=1):
        pred, receipts, diagnostics = forecast(d)
    d["forecast_delta"] = pred
    d["arm"] = pred > 0
    receipt_frame = pd.DataFrame(receipts)
    receipt_frame["last_train_exit_ns"] = pd.array([x["last_train_exit_ns"] for x in receipts],dtype="Int64")
    receipt_frame.to_csv(OUT / "training_receipts.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "permutations.csv", index=False)
    d.to_parquet(OUT / "decisions.parquet",index=False)
    signal = d.signal_ns.to_numpy()
    fold = d.fold_id.to_numpy()
    accept = d.context_threshold.ne(0).to_numpy()
    event = d.decision_ns.ge(0).to_numpy()
    b, be = d.cash_base.to_numpy(), d.exit_base.to_numpy()
    p, pe = d.cash_protect.to_numpy(), d.exit_protect.to_numpy()
    base_slots = session_rule.release.queue(signal, be, accept)
    assert np.isclose(np.nansum(b[base_slots]),293.3)
    ledger, summary, weekly = [], [], {}

    def replay(name, policy, legacy=False, save=False):
        cash = d.cash_lock2.to_numpy() if legacy else np.where(policy,p,b)
        ends = d.exit_lock2.to_numpy() if legacy else np.where(policy,pe,be)
        slots = session_rule.release.queue(signal,ends,accept)
        known = slots & np.isfinite(cash)
        w = np.bincount(fold[known],weights=cash[known],minlength=WEEKS)
        common = base_slots & np.isfinite(cash) & np.isfinite(b)
        paired = cash[common]-b[common]
        equity = np.r_[0., np.cumsum(cash[known])]
        # Paired portfolio sessions excluding a date whenever either account has unknown cash.
        bad_dates = np.union1d(d.date[slots & ~known], d.date[base_slots & ~np.isfinite(b)])
        full = ~d.date.isin(bad_dates).to_numpy()
        s = dict(policy=name,known=int(known.sum()),unknown=int((slots&~known).sum()),
            arms_used=None if legacy else int((slots & policy).sum()),
            exits_changed=int((slots & (ends != be)).sum()),known_sum=float(w.sum()),
            dd_known=float((np.maximum.accumulate(equity)-equity).max()),
            common_slot_pairs=int(common.sum()),paired_known_delta=float(paired.sum()),
            protected_value=float(paired[paired>0].sum()),forgone_value=float(-paired[paired<0].sum()),
            common_complete_dates=int(d.date[full].nunique()),complete_date_delta=float(
                cash[known & full].sum()-b[base_slots & full].sum()))
        if save:
            ledger.append(pd.DataFrame(dict(origin_id=d.origin_id[slots], policy=name,
                has_retracement=event[slots],forecast=pred[slots],exit_ns=ends[slots],cash=cash[slots])))
            summary.append(s)
            weekly[name]=w
        return s,w

    zero = np.zeros(len(d),bool)
    learned = d.arm.to_numpy()
    replay("original",zero,save=True)
    replay("always_lock_after_2",zero,legacy=True,save=True)
    replay("always_lock_on_pullback",event,save=True)
    replay("weekly_model",learned,save=True)
    rng = np.random.default_rng(SEED)
    groups = [g.index.to_numpy() for _,g in d.loc[event & accept].groupby(["fold_id","session_bucket"])]
    random_weeks, random_rows = [], []
    for draw in range(1000):
        arm = zero.copy()
        for idx in groups:
            arm[idx] = rng.permutation(learned[idx])
        assert (arm & accept).sum() == (learned & accept).sum()
        s,w = replay("matched_random",arm)
        random_rows.append(s)
        random_weeks.append(w)
    random_rows = pd.DataFrame(random_rows)
    random_rows.to_csv(OUT / "random.csv",index=False)
    weekly["matched_random_mean"] = np.mean(random_weeks,axis=0)
    (pd.DataFrame(weekly).rename_axis("fold")).to_csv(OUT/"weekly.csv")
    pd.DataFrame(summary).to_csv(OUT / "accounts.csv",index=False)
    pd.concat(ledger,ignore_index=True).to_parquet(OUT / "accounts.parquet",index=False)
    comp = []
    for ctl in ["original","always_lock_on_pullback","matched_random_mean"]:
        diff = weekly["weekly_model"] - weekly[ctl]
        comp.append(dict(control=ctl,delta=float(diff.sum()),interval=ci_totals(diff,rng)))
    evidence = d[d.forecast_delta.notna() & d.cash_base.notna() & d.cash_protect.notna()].copy()
    evidence["realised_delta"] = evidence.cash_protect-evidence.cash_base
    calibration = evidence.groupby("arm").agg(n=("origin_id","size"),score=("forecast_delta","mean"),
                actual=("realised_delta","mean"),changed=("realised_delta",lambda x: x.ne(0).sum()))
    calibration.to_csv(OUT / "forecast_realisation.csv")
    receipt = dict(comparisons=comp,dates=[str(d.date.min()),str(d.date.max())],
        random_tail=float((1+(random_rows.known_sum>=weekly["weekly_model"].sum()).sum())/(1+len(random_rows))),
        random_used_range=np.quantile(random_rows.arms_used,[.025,.975]).tolist(),
        random_known_sum_range=np.quantile(random_rows.known_sum,[.025,.975]).tolist(),
        random_complete_delta_mean=float(random_rows.complete_date_delta.mean()),
        input_hashes={str(f.relative_to(RUN)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [
            RUN/"protection/native_actions.parquet",RUN/"race/predictions.parquet"]})
    (OUT/"result.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=="__main__":
    main()
