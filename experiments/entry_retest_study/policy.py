"""Weekly comparison of late vs early retest decisions, fixed size, native GC BBO."""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, FunctionTransformer
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research_results/entry_retest_study"
OUT = DATA / "policy"
PREVIOUS = ROOT / "research_results/trader_learning_study/protection/decomposed/predictions.parquet"
sys.path.insert(0, str(ROOT / "research_results/gc_weekly_sequence_20261124/anchor"))
from release import queue

SEED = 271126
WEEKS = 44
DRAWS = 1000
HGB = dict(max_iter=60, max_leaf_nodes=5, learning_rate=.05, min_samples_leaf=20,
           l2_regularization=2., early_stopping=False, random_state=SEED)
COMPONENTS = ["p_gain", "p_loss", "avg_gain", "avg_loss"]
RETEST_ADDITIONS = ["retest_seconds", "rt_mark", "rt_spread", "rt_peak", "rt_progress_fraction",
                    "rt_path", "rt_recoveries", "rt_change_5s", "rt_trade_volume", "rt_trade_flow",
                    "rt_quote_imbalance"]


def fit_value(kind, x, delta):
    """Fit the same sign/size target with a linear or nonlinear estimator."""
    if kind not in ("linear", "tree"):
        raise ValueError(kind)
    y = np.round(np.asarray(delta, dtype=float), 8)
    assert np.isfinite(y).all() and len(x) == len(y)
    transform = None
    if kind == "linear":
        transform = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
                                  RobustScaler(), FunctionTransformer(np.clip, kw_args={"a_min": -8, "a_max": 8}))
        x = transform.fit_transform(x)
    sign = np.sign(y).astype(int)
    if len(np.unique(sign)) == 1:
        classifier = int(sign[0])
    else:
        classifier = (LogisticRegression(C=1., max_iter=500) if kind == "linear"
                      else HistGradientBoostingClassifier(**HGB))
        classifier.fit(x, sign)
    sizes = []
    for label in [1,-1]:
        select = sign == label
        amounts = np.abs(y[select])
        if len(amounts) >= 40:
            model = Ridge(alpha=20.) if kind == "linear" else HistGradientBoostingRegressor(**HGB)
            sizes.append(model.fit(x[select], amounts))
        else:
            sizes.append(float(amounts.mean()) if len(amounts) else 0.)
    return dict(transform=transform, classifier=classifier, sizes=sizes)


def predict_value(bundle, x):
    """Return p_gain, p_loss, E[gain|gain], E[loss size|loss]."""
    if bundle["transform"] is not None:
        x = bundle["transform"].transform(x)
    classifier = bundle["classifier"]
    probabilities = np.zeros((len(x), 3))
    if isinstance(classifier, int):
        probabilities[:, classifier + 1] = 1.
    else:
        probabilities[:, classifier.classes_ + 1] = classifier.predict_proba(x)
    sizes = [np.full(len(x), model) if isinstance(model, float) else np.maximum(0., model.predict(x))
             for model in bundle["sizes"]]
    return np.column_stack([probabilities[:, 2], probabilities[:, 0], *sizes])


def forecasts(d, early, late):
    event = d.retest_ns.ge(0)
    delta = (d.cash_close - d.cash_base).round(8)
    latest = d[["exit_close", "exit_base"]].max(axis=1)
    options = {"prior": ("prior", []), "linear_early": ("linear", early), "linear_retest": ("linear", late),
               "tree_early": ("tree", early), "tree_retest": ("tree", late)}
    predicts = {name: np.full((len(d), 4), np.nan) for name in options}
    receipts, bundles = [], {}
    for fold, now in d.groupby("fold_id"):
        cut = int(now.signal_ns.min())
        train = event & d.fold_id.lt(fold) & delta.notna() & latest.lt(cut)
        index = now.index[event.loc[now.index]]
        available = int(latest[train].max()) if train.any() else None
        assert available is None or available < cut
        receipts.append(dict(fold_id=int(fold), cutoff_ns=cut, max_label_ns=available, pairs=int(train.sum()),
                             test_retests=len(index), positive=int(delta[train].gt(0).sum()),
                             negative=int(delta[train].lt(0).sum())))
        if train.sum() < 50 or not len(index):
            continue
        y = delta[train].to_numpy()
        for name, (kind, features) in options.items():
            if kind == "prior":
                gains, losses = y[y>0], -y[y<0]
                predicts[name][index] = [len(gains)/len(y), len(losses)/len(y),
                                         np.mean(gains) if gains.size else 0., np.mean(losses) if losses.size else 0.]
            else:
                model = fit_value(kind, d.loc[train,features], y)
                predicts[name][index] = predict_value(model, d.loc[index,features])
                bundles[name] = (int(fold), features, model)
    joblib.dump(bundles, OUT / "last_models.joblib")
    for name, (fold, features, model) in joblib.load(OUT / "last_models.joblib").items():
        idx = d.index[event & d.fold_id.eq(fold)]
        np.testing.assert_allclose(predict_value(model, d.loc[idx,features]), predicts[name][idx], rtol=0, atol=0)
    (OUT / "training.json").write_text(json.dumps(receipts, indent=2))
    old = pd.read_parquet(PREVIOUS).set_index("origin_id",verify_integrity=True).loc[d.origin_id]
    np.testing.assert_array_equal(old.signal_ns, d.signal_ns)
    # Same precommitted decision as the historical earlier model, with conditional execution at retest.
    early_prediction = old[COMPONENTS].to_numpy(copy=True)
    early_prediction[~event.to_numpy()] = np.nan
    predicts["precommit_pullback"] = early_prediction
    info = d[["origin_id","date","fold_id","session_bucket","retest_ns","decision_ns","signal_ns",
              "exit_base","exit_close","cash_base","cash_close","context_threshold"]].copy()
    info["delta"] = delta
    parts = []
    for name, pred in predicts.items():
        frame = info.assign(policy=name)
        frame[COMPONENTS] = pred
        frame["p_unchanged"] = 1-frame.p_gain-frame.p_loss
        frame["score"] = frame.p_gain*frame.avg_gain-frame.p_loss*frame.avg_loss
        frame["close"] = frame.score.gt(0) & event
        parts.append(frame)
    simple = {"hold": np.zeros(len(d), bool), "always_close": event,
              "fast_rule": event & d.retest_seconds.le(10.)}
    for name, close in simple.items():
        frame = info.assign(policy=name, close=close, score=np.nan, p_unchanged=np.nan)
        frame[COMPONENTS] = np.nan
        parts.append(frame)
    pred = pd.concat(parts, ignore_index=True)
    pred.to_parquet(OUT/"predictions.parquet", index=False)
    return pred


def summarize_accounts(d, pred):
    signal, fold = d.signal_ns.to_numpy(), d.fold_id.to_numpy()
    eligible = d.context_threshold.ne(0).to_numpy()
    event = d.retest_ns.ge(0).to_numpy()
    base, close = d.cash_base.to_numpy(), d.cash_close.to_numpy()
    base_end, close_end = d.exit_base.to_numpy(), d.exit_close.to_numpy()
    original = queue(signal, base_end, eligible)
    np.testing.assert_allclose(np.nansum(base[original]), 293.3)
    any_missing = eligible & (~np.isfinite(base) | ~np.isfinite(close))
    fixed = ~d.date.isin(d.date[any_missing]).to_numpy()
    assert len(np.bincount(fold[fixed], minlength=WEEKS))==WEEKS
    groups = [g.index.to_numpy() for _,g in d.loc[event & eligible].groupby(["fold_id","session_bucket"])]
    cash_rows, ledgers, totals, complete = [], [], {}, {}
    nulls, null_full = {}, {}
    comparison = []
    rng_ci = np.random.default_rng(SEED)
    starts = rng_ci.integers(0,WEEKS,size=(5000,(WEEKS+3)//4))
    block = ((starts[:,:,None]+np.arange(4))%WEEKS).reshape(5000,-1)[:,:WEEKS]

    def integral(known, money):
        return np.bincount(fold[known], weights=money[known], minlength=WEEKS)

    def simulate(on):
        ends = np.where(on,close_end,base_end)
        cash = np.where(on,close,base)
        slots = queue(signal, ends, eligible)
        known = slots & np.isfinite(cash)
        return slots, known, ends, cash, integral(known, cash), integral(known & fixed, cash)

    for name, g in pred.groupby("policy", sort=False):
        np.testing.assert_array_equal(d.origin_id, g.origin_id)
        on = g.close.to_numpy(dtype=bool)
        assert not (on & ~event).any()
        slots, known, ends, cash, weekly, full = simulate(on)
        np.testing.assert_equal(known[slots & fixed], True)
        times = np.where(ends[slots]>=0, ends[slots],signal[slots]+901_000_000_000)
        assert (signal[slots][1:] >= times[:-1]).all()
        paired = original & np.isfinite(cash) & np.isfinite(base)
        common = slots & original & fixed
        extra, missed = slots & ~original & fixed, original & ~slots & fixed
        effect = (cash-base)[paired]
        diff_common = (cash-base)[common].sum()
        queue_diff = cash[extra].sum() - base[missed].sum()
        np.testing.assert_allclose(full.sum()-base[original&fixed].sum(), diff_common+queue_diff, atol=1e-8)
        equity = np.r_[0.,cash[known].cumsum()]
        cash_rows.append(dict(policy=name, known=int(known.sum()), unknown=int((slots&~known).sum()),
                         cash=weekly.sum(), fixed_cash=full.sum(), fixed_trades=int((slots&fixed).sum()),
                         close_requested=int((on&eligible).sum()),close_executed=int((slots&on&known).sum()),
                         close_unknown=int((slots&on&~known).sum()), dd_known=(np.maximum.accumulate(equity)-equity).max(),
                         same_slots=int(paired.sum()), saved=effect.clip(0).sum(), forgone=-effect.clip(max=0).sum(),
                         fixed_shared=int(common.sum()),fixed_shared_effect=diff_common, fixed_extra=int(extra.sum()),
                         fixed_extra_cash=cash[extra].sum(),fixed_missed=int(missed.sum()),fixed_missed_cash=base[missed].sum()))
        ledger = d.loc[slots, ["origin_id","date","fold_id","signal_ns","retest_ns"]].copy()
        ledger["policy"], ledger["close"], ledger["cash"], ledger["exit_ns"] = name, on[slots], cash[slots], ends[slots]
        ledger["fixed_date"] = fixed[slots]
        ledgers.append(ledger)
        totals[name], complete[name] = weekly,full
        if name in ("hold","always_close"):
            continue
        rng_null = np.random.default_rng(SEED+1)
        rand_week, rand_full = [], []
        random_counts = []
        for _ in range(DRAWS):
            decision = np.zeros(len(d),bool)
            for group in groups:
                decision[group] = rng_null.permutation(on[group])
            assert decision.sum() == (on & eligible).sum()
            r_slots,r_known,_,_,w, wfull = simulate(decision)
            rand_week.append(w)
            rand_full.append(wfull)
            random_counts.append([r_slots.sum(), r_known.sum(), (r_slots & decision).sum()])
        for collection, weeks in [(nulls,rand_week), (null_full,rand_full)]:
            collection[name] = np.asarray(weeks)
        cash_rows[-1].update(random_mean_admitted=np.mean(random_counts,axis=0)[0],
                             random_mean_known=np.mean(random_counts,axis=0)[1],
                             random_mean_close_requested_on_account=np.mean(random_counts,axis=0)[2])
    for name in totals:
        controls = list(dict.fromkeys(["hold","fast_rule","always_close","prior","precommit_pullback"]))
        if name == "tree_retest":
            controls += ["tree_early","linear_retest"]
        elif name == "linear_retest":
            controls += ["linear_early"]
        for scope, weeks, null in [("observed",totals,nulls),("fixed_dates",complete,null_full)]:
            available = {c:weeks[c] for c in controls if c!=name}
            if name in null:
                available["matched_random"] = null[name].mean(axis=0)
            for label, bench in available.items():
                delta = weeks[name]-bench
                lo,hi = np.quantile(delta[block].sum(axis=1),[.025,.975])
                p = ((1+(null[name].sum(axis=1)>=weeks[name].sum()-1e-7).sum())/(1+DRAWS)
                     if label=="matched_random" else np.nan)
                comparison.append(dict(policy=name,control=label,scope=scope,portfolio=weeks[name].sum(),
                                       control_cash=bench.sum(),delta=delta.sum(),lo=lo,hi=hi,
                                       without_best_week=delta.sum()-delta.max(), permutation_p=p))
    pd.concat(ledgers,ignore_index=True).to_parquet(OUT/"ledger.parquet",index=False)
    pd.DataFrame(cash_rows).to_csv(OUT/"accounts.csv",index=False)
    pd.DataFrame(comparison).to_csv(OUT/"comparisons.csv",index=False)
    for scope, weeks, nulls_by_policy in [("all",totals,nulls),("fixed",complete,null_full)]:
        table = pd.DataFrame(weeks)
        for name, draws in nulls_by_policy.items():
            table[name+"_matched_random"] = draws.mean(axis=0)
        table.rename_axis("fold_id").to_csv(OUT/("weekly_"+scope+".csv"))
    return dict(common_complete_dates=int(d.date[fixed].nunique()),offers=len(d),retests=int(event.sum()),
                fixed_dates=sorted(map(str,d.date[fixed].unique())),null_draws=DRAWS,
                known_closures=dict(zip([r["policy"] for r in cash_rows],[r["known"] for r in cash_rows])))


def prediction_metrics(pred):
    rows=[]
    for name, g in pred.dropna(subset=["score","delta"]).groupby("policy"):
        nonzero=g.delta.ne(0)
        y=g.delta.gt(0)
        for select, part in g.groupby("close"):
            rows.append(dict(policy=name, close=bool(select), n=len(part), mean_score=part.score.mean(),
                             mean_delta=part.delta.mean(), gain_fraction=part.delta.gt(0).mean(),
                             loss_fraction=part.delta.lt(0).mean(), expected_gain_probability=part.p_gain.mean(),
                             expected_loss_probability=part.p_loss.mean()))
        odds=g.p_gain+g.p_loss
        good=nonzero & odds.gt(0)
        auc=np.nan if good.sum()<2 or y[good].nunique()<2 else roc_auc_score(y[good], g.loc[good,"p_gain"]/odds[good])
        rows.append(dict(policy=name,close="all",n=len(g),mean_score=g.score.mean(),mean_delta=g.delta.mean(),
                         gain_fraction=y.mean(),loss_fraction=g.delta.lt(0).mean(),conditional_auc=auc,
                         brier_gain=np.mean((g.p_gain-y)**2),mae_cash=np.mean(np.abs(g.score-g.delta))))
    pd.DataFrame(rows).to_csv(OUT/"prediction_metrics.csv",index=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path=DATA/"paths.parquet"
    input_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    bank=json.loads((DATA/"features.json").read_text(encoding="utf-8-sig"))
    early=bank["EARLY_FEATURES"]
    assert set(RETEST_ADDITIONS) <= set(bank["RETEST_FEATURES"])
    late=early + RETEST_ADDITIONS
    d=pd.read_parquet(path).reset_index(drop=True)
    assert len(d)==2500 and d.origin_id.is_unique and d.signal_ns.is_monotonic_increasing
    assert all(x not in late for x in ["cash_close","cash_base","exit_close","exit_base","status","delta"])
    with threadpool_limits(limits=1):
        pred=forecasts(d,early,late)
        receipt=summarize_accounts(d,pred)
    prediction_metrics(pred)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == input_hash
    receipt.update(paths_sha256=input_hash,early_features=early,
                   full_features=late, earlier_policy_sha256=hashlib.sha256(PREVIOUS.read_bytes()).hexdigest())
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2))
    print(pd.read_csv(OUT/"accounts.csv")[["policy","known","unknown","cash","fixed_cash","dd_known"]].to_string(index=False))


if __name__=="__main__":
    main()
