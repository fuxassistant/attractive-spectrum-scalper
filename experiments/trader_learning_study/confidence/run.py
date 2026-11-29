"""Frozen, chronological probability and fixed-size execution study on GC."""
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "research_results/gc_weekly_sequence_20261124"
OUT = ROOT / "research_results/trader_learning_study/confidence"


def probability(calibrator, raw):
    logits = np.log(np.clip(raw, 1e-8, 1) / np.clip(1 - raw, 1e-8, 1))
    return calibrator.predict_proba(logits[:, None])[:, 1]


def release(frame, actions):
    free = -1
    selected = np.zeros(len(actions), dtype=bool)
    for i, (clock, close, action) in enumerate(zip(frame.signal_ns, frame.exit_ns, actions)):
        if action and clock >= free:
            selected[i] = True
            free = close if close >= 0 else clock + 901_000_000_000
    return selected


def week_ci(values, counts=None):
    values = np.asarray(values)
    rng = np.random.default_rng(62025)
    starts = rng.integers(len(values), size=(2000, (len(values) + 1) // 2))
    blocks = np.stack([starts, (starts + 1) % len(values)], axis=2)
    selected = blocks.reshape(len(blocks), -1)[:, :len(values)]
    totals = values[selected].sum(axis=1)
    if counts is not None:
        totals = totals / np.asarray(counts)[selected].sum(axis=1)
    return np.quantile(totals, [.025, .975])


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(SRC / "evaluation/ledger.parquet").sort_values(
        ["signal_ns", "priority", "origin_id"]).reset_index(drop=True)
    meta = pd.read_parquet(SRC / "data/meta.parquet").set_index("origin_id", verify_integrity=True)
    schema = json.loads((SRC / "data/schema.json").read_text())
    with np.load(SRC / "data/arrays.npz") as bank:
        indices = pd.Index(bank["origin_id"]).get_indexer(d.origin_id)
        assert (indices >= 0).all() and len(d) == d.origin_id.nunique() == 44_200
        X = bank["static"][indices]
        assert X.shape[1] == len(schema["static_names"]) == 65
        for key, column in [("cash_follow", "follow"), ("cash_invert", "opp")]:
            np.testing.assert_allclose(bank[key][indices], d[column], atol=1e-4, equal_nan=True)
    m = meta.loc[d.origin_id]
    assert np.all(m.signal_ns.to_numpy() == d.signal_ns.to_numpy())
    weeks = d.week.drop_duplicates().tolist()
    assert len(weeks) == 44 and sorted(weeks) == weeks
    known = d.follow.notna().to_numpy()
    assert np.array_equal(known, d.opp.notna()) and not (d.follow.gt(0) & d.opp.gt(0)).any()
    opportunity = (d.follow.gt(0) | d.opp.gt(0)).to_numpy()
    targets = dict(any_win=(opportunity, known), follow_if_any=(d.follow.gt(0).to_numpy(), known & opportunity),
                   follow_loss4=(d.follow.le(-4).to_numpy(), known), invert_loss4=(d.opp.le(-4).to_numpy(), known))
    tr = d.week.isin(weeks[:20]).to_numpy()
    ca = d.week.isin(weeks[20:28]).to_numpy()
    te = d.week.isin(weeks[28:]).to_numpy()
    assert m.label_available_ns[tr & known].max() < d.signal_ns[ca].min()
    assert m.label_available_ns[ca & known].max() < d.signal_ns[te].min()
    assert np.array_equal(release(d, np.ones(len(d))), d.common)
    pred, raw_scores, models, bases = {}, {}, {}, {}
    for name, (y, support) in targets.items():
        fit = tr & support
        calibration = ca & support
        tree = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=9, learning_rate=.065,
                                              min_samples_leaf=100, l2_regularization=2,
                                              early_stopping=False, random_state=423)
        tree.fit(X[fit], y[fit])
        raw = tree.predict_proba(X)[:, 1]
        raw_scores[name] = raw
        logits = np.log(raw[calibration] / (1 - raw[calibration]))
        platt = LogisticRegression(C=10).fit(logits[:, None], y[calibration])
        pred[name] = probability(platt, raw)
        models[name] = (tree, platt)
        bases[name] = y[calibration].mean()
    sign = np.where(pred["follow_if_any"] >= .5, 1, -1)
    selected_pnl = np.where(sign == 1, d.follow, d.opp)
    selected_win = pred["any_win"] * np.maximum(pred["follow_if_any"], 1-pred["follow_if_any"])
    selected_risk = np.where(sign == 1, pred["follow_loss4"], pred["invert_loss4"])
    for name, y, score in [("chosen_win", selected_pnl > 0, selected_win),
                           ("chosen_loss4", selected_pnl <= -4, selected_risk)]:
        targets[name] = (y, known)
        pred[name] = score
        bases[name] = y[ca & known].mean()
    metrics, bins, improvement = [], [], []
    for pop, population in [("all", te), ("fixed", te & d.common)]:
        for name, (y, valid) in targets.items():
            mask = np.asarray(population & valid)
            score = pred[name][mask]
            result = y[mask].astype(float)
            base = bases[name]
            gain = (result - base)**2 - (result - score)**2
            group = pd.DataFrame({"week": d.week[mask].to_numpy(), "gain": gain})
            weekly = group.groupby("week").gain
            ci = week_ci(weekly.sum(),weekly.size())
            metrics.append(dict(population=pop, target=name, n=len(result), auc=roc_auc_score(result, score),
                                actual=result.mean(), predicted=score.mean(), prior=base,
                                brier=brier_score_loss(result, score), brier_prior=np.mean((result-base)**2),
                                brier_raw=brier_score_loss(result, raw_scores[name][mask]) if name in raw_scores else np.nan,
                                gain_lower=ci[0], gain_upper=ci[1]))
            by = np.minimum((score*10).astype(int), 9)
            for k in np.unique(by):
                ids = by == k
                bins.append(dict(population=pop,target=name, low=k/10,high=(k+1)/10,n=int(ids.sum()),
                                 predicted=score[ids].mean(), actual=result[ids].mean()))
    win_cut = np.quantile(selected_win[ca], .75)
    risk_cut = np.median(selected_risk[ca])
    passed = selected_win >= win_cut
    trades = dict(follow=np.ones(len(d), dtype=int), invert=-np.ones(len(d), dtype=int),
                  wait=np.zeros(len(d), dtype=int), direction=sign, confident=sign * passed,
                  bounded=sign * passed * (selected_risk <= risk_cut))
    money = {}
    for side in ["follow", "opp"]:
        reg = HistGradientBoostingRegressor(max_iter=65, max_leaf_nodes=9, learning_rate=.065,
                                            min_samples_leaf=100,l2_regularization=2,
                                            early_stopping=False,random_state=423)
        reg.fit(X[tr & known],d[side][tr & known])
        raw = reg.predict(X).reshape(-1,1)
        linear = LinearRegression().fit(raw[ca & known], d[side][ca & known])
        money[side] = linear.predict(raw)
        models["usd_"+side] = (reg,linear)
    best_cash = np.maximum(money["follow"], money["opp"])
    trades["positive_ev_exploratory"] = np.where(money["follow"] >= money["opp"],1,-1) * (best_cash>0)
    accounts, ledger = [], d.loc[te, ["origin_id","signal_ns","week","date","family","scale",
                                      "session_bucket","common","follow","opp"]].copy()
    for name in pred:
        ledger[name] = pred[name][te]
    for name,score in money.items():
        ledger["ev_"+name] = score[te]
    for policy, a in trades.items():
        action = a[te]
        ledger[policy+"_action"] = action
        for clock, admitted in [("fixed", d.common[te].to_numpy() & (action != 0)),
                                ("released", release(d[te], action))]:
            pnl = np.where(action==1, d.follow[te], d.opp[te])
            cash = pnl[admitted & known[te]]
            accounts.append(dict(policy=policy, clock=clock, signals=len(action),trades=int(admitted.sum()),
                                 unknown=int((admitted & ~known[te]).sum()), known_usd=cash.sum(),
                                 loss4_usd=cash[cash<=-4].sum(), worst=cash.min() if len(cash) else np.nan,
                                 loss4_rate=(cash<=-4).mean() if len(cash) else np.nan,
                                 win_rate=(cash>0).mean() if len(cash) else np.nan))
            ledger[policy+"_"+clock] = admitted
        # Offline conditional expectation of shuffling the actions on identical observed slots.
        slots = ledger[ledger.common & ledger.follow.notna()].copy()
        group = slots.groupby(["date","session_bucket","scale","family"], observed=True)
        f = slots[policy+"_action"].eq(1)
        i = slots[policy+"_action"].eq(-1)
        expected = group.follow.transform("mean") * f + group.opp.transform("mean") * i
        realized = slots.follow * f + slots.opp * i
        week_delta = (realized - expected).groupby(slots.week).sum()
        lo, hi = week_ci(week_delta)
        improvement.append(dict(policy=policy,known_fixed=realized.sum(),matched_random=expected.sum(),
                                delta=week_delta.sum(),two_week_boot_lower=lo,two_week_boot_upper=hi))
    pd.DataFrame(metrics).to_csv(OUT/"scores.csv", index=False)
    pd.DataFrame(bins).to_csv(OUT/"reliability.csv", index=False)
    pd.DataFrame(improvement).to_csv(OUT/"matched.csv", index=False)
    pd.DataFrame(accounts).to_csv(OUT/"accounts.csv", index=False)
    ledger.to_parquet(OUT/"predictions.parquet", index=False)
    joblib.dump(models, OUT/"models.joblib", compress=3)
    receipt = dict(feature_names=schema["static_names"], cash_units="USD/oz", extra_commission=0, latency_ms=100,
                   win_cut=win_cut, risk_cut=risk_cut, test_dates=[str(d.date[te].min()),str(d.date[te].max())],
                   days=int(d.date[te].nunique()),weeks=[weeks[0],weeks[20],weeks[28],weeks[-1]],
                   splits={k:dict(all=int(mask.sum()),known=int((mask & known).sum()))
                           for k,mask in [("train",tr),("calibrate",ca),("test",te)]},
                   sources={})
    for file in ["data/arrays.npz","data/meta.parquet","evaluation/ledger.parquet","data/schema.json"]:
        with (SRC/file).open("rb") as handle:
            receipt["sources"][file] = hashlib.file_digest(handle, "sha256").hexdigest()
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
