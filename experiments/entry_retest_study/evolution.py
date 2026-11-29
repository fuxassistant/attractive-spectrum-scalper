"""Compare learning histories on the identical final 16 weeks of executable retests."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from policy import fit_value, predict_value


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "research_results/entry_retest_study"
OUT = BASE / "evolution"
sys.path.insert(0, str(ROOT / "research_results/gc_weekly_sequence_20261124/anchor"))
from release import queue


def nested_days(past, fraction, seed):
    if fraction == 1:
        return past
    days = past[["fold_id", "date"]].drop_duplicates().copy()
    assert days.date.is_unique
    days["order"] = days.date.map(lambda d: hashlib.sha256(f"retest-{seed}/{d}".encode()).hexdigest())
    chosen = []
    for _, block in days.groupby(days.fold_id // 4):
        count = int(np.ceil(fraction * len(block)))
        chosen.extend(block.sort_values("order").date.iloc[:count])
    return past[past.date.isin(chosen)]


def collect_forecasts(d, features, seed=163, portions=(.25, .5, 1.)):
    maturity = d[["exit_base", "exit_close"]].max(axis=1)
    known = d.retest_ns.ge(0) & d.cash_base.notna() & d.cash_close.notna()
    rows, fits = [], []
    frozen = {}
    for fold in range(28, 44):
        now = d[d.fold_id == fold]
        if now.empty:
            continue
        cut = int(now.signal_ns.min())
        past = d[known & d.fold_id.lt(fold) & maturity.lt(cut)]
        current = now[now.retest_ns >= 0]
        for portion in portions:
            training = nested_days(past, portion, seed)
            assert len(training) >= 50 and maturity.loc[training.index].max() < cut
            y = (training.cash_close - training.cash_base).round(8).to_numpy()
            for algo in ["linear", "tree"]:
                model = fit_value(algo, training[features], y)
                config = f"days{int(100*portion)}"
                fits.append(dict(algo=algo, history=config, fold_id=fold, n=len(y),
                                 days=training.date.nunique(), cut_ns=cut,
                                 last_label_ns=int(maturity.loc[training.index].max())))
                models = {config: model}
                if portion == 1:
                    if algo not in frozen:
                        assert fold == 28
                        frozen[algo] = model
                    models["frozen28"] = frozen[algo]
                for schedule, bundle in models.items():
                    if current.empty:
                        continue
                    outputs = predict_value(bundle, current[features])
                    part = current[["origin_id", "fold_id"]].copy()
                    part["algo"], part["history"] = algo, schedule
                    part[["p_gain", "p_loss", "avg_gain", "avg_loss"]] = outputs
                    part["score"] = part.p_gain * part.avg_gain - part.p_loss * part.avg_loss
                    assert np.isfinite(part.score).all()
                    rows.append(part)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(fits)


def metrics(block):
    known = block[block.score.notna() & block.cash_close.notna() & block.cash_base.notna()].copy()
    delta = (known.cash_close - known.cash_base).round(8)
    nonzero = delta.ne(0)
    den = known.p_gain + known.p_loss
    conditional = (known.p_gain / den.where(den > 0)).fillna(.5)
    other_score = 1 - den
    brier = ((known.p_gain - delta.gt(0))**2 + (known.p_loss - delta.lt(0))**2
             + (other_score - delta.eq(0))**2).mean()
    target = delta[nonzero] > 0
    auc = roc_auc_score(target, conditional[nonzero]) if target.nunique() > 1 else np.nan
    used = block[block.admitted]
    return dict(events=len(known), n_sign=int(nonzero.sum()), auc_sign=auc, brier3=brier,
                predicted_increment=known.score.mean(), observed_increment=delta.mean(),
                used=int(len(used)), unknown=int(used.cash.isna().sum()),
                close_count=int(used.close.sum()), known_net=used.cash.sum(),
                fixed_dates_net=used.loc[used.full, "cash"].sum(),
                common_dates=int(block.loc[block.full, "date"].nunique()))


def evaluate(d, pred):
    period = d[d.fold_id >= 28].copy()
    requested = period.context_threshold.ne(0)
    bad = period[requested & (period.cash_close.isna() | period.cash_base.isna())]
    period["full"] = ~period.date.isin(bad.date)
    signal = period.signal_ns.to_numpy()
    admit = requested.to_numpy()
    baseline = queue(signal, period.exit_base.to_numpy(), admit)
    result, weekly = [], []
    for (algo, history), group in pred.groupby(["algo", "history"]):
        block = period.merge(group.drop(columns="fold_id"), on="origin_id", how="left", validate="one_to_one")
        assert block.signal_ns.is_monotonic_increasing
        assert np.array_equal(block.score.notna(), block.retest_ns.ge(0))
        block["close"] = block.score.gt(0)
        exit_ns = np.where(block.close, block.exit_close, block.exit_base)
        block["cash"] = np.where(block.close, block.cash_close, block.cash_base)
        block["admitted"] = queue(signal, exit_ns, admit)
        block["hold_slot"] = baseline
        block["phase"] = (block.fold_id - 28) // 4 + 1
        for phase, sub in [("all", block), *block.groupby("phase")]:
            row = metrics(sub)
            hold = sub[sub.hold_slot]
            row.update(algo=algo, history=history, phase=str(phase),
                       baseline_net=hold.cash_base.sum(), hold_unknown=int(hold.cash_base.isna().sum()),
                       fixed_delta=row["fixed_dates_net"] - hold.loc[hold.full, "cash_base"].sum())
            result.append(row)
        for week, sub in block.groupby("fold_id"):
            weekly.append(dict(algo=algo, history=history, fold_id=week,
                               all_known=sub.loc[sub.admitted, "cash"].sum(),
                               full=sub.loc[sub.admitted & sub.full, "cash"].sum(),
                               hold_full=sub.loc[sub.hold_slot & sub.full, "cash_base"].sum()))
    return pd.DataFrame(result), pd.DataFrame(weekly)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    bank = json.loads((BASE / "features.json").read_text())
    features = bank["EARLY_FEATURES"] + bank["RETEST_FEATURES"]
    assert len(features) == 21
    d = pd.read_parquet(BASE / "paths.parquet").sort_values(["signal_ns"], kind="stable")
    assert d.origin_id.is_unique and set(d.fold_id.unique()) == set(range(44))
    with threadpool_limits(limits=1):
        predictions, fits = collect_forecasts(d, features)
    scores, weekly = evaluate(d, predictions)
    fits.to_csv(OUT / "fits.csv", index=False)
    predictions.to_parquet(OUT / "predictions.parquet", index=False)
    scores.to_csv(OUT / "scores.csv", index=False)
    weekly.to_csv(OUT / "weeks.csv", index=False)
    # The full-data fit must match the main experiment, to isolate training history.
    policy = pd.read_parquet(BASE / "policy/predictions.parquet")
    checks = {}
    for algo in ["linear", "tree"]:
        found = predictions[(predictions.algo == algo) & (predictions.history == "days100")]
        ref = policy[policy.policy.eq(f"{algo}_retest")].set_index("origin_id", verify_integrity=True)
        reference = ref.loc[found.origin_id, "score"].to_numpy()
        np.testing.assert_allclose(found.score, reference, rtol=1e-6, atol=1e-7)
        checks[algo] = float(np.abs(found.score.to_numpy() - reference).max())
    print(scores[scores.phase == "all"].round(3).to_string(index=False))
    (OUT / "checks.json").write_text(json.dumps(dict(features=features,
            main_forecast_max_diff=checks, fits=len(fits), test_folds=16), indent=2))


if __name__ == "__main__":
    main()
