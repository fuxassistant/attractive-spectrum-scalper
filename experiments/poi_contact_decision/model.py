"""Weekly causal prediction of the executable advantage of closing at contact."""
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_results/poi_contact_decision"
MATURITY_NS = 900_100_000_000
POSITION = ["elapsed_s", "mark", "spread"]
PATH = ["mfe", "mae", "giveback", "mark_change_1s", "mark_change_5s", "path_efficiency",
        "quote_changes", "approach_velocity", "turns_2", "turns_5"]
CONTEXT = ["level_distance", "level_scales", "level_events", "level_age_s", "level_direction",
           "prior_bricks", "prior_seconds", "prior_net"]
FULL = POSITION + PATH + CONTEXT
SETS = {"intercept": [], "timer": ["elapsed_s"], "position": POSITION, "full": FULL, "shuffle": FULL}
PARAMS = dict(max_iter=30, max_leaf_nodes=5, max_bins=63, min_samples_leaf=60, early_stopping=False,
              learning_rate=.08, l2_regularization=3., random_state=1127)


def learned(clf, x):
    return np.full(len(x), clf) if isinstance(clf, float) else clf.predict(x)


def conditional_order(frame, kind, rng):
    keys = frame[["side"]].copy()
    if kind != "position":
        keys["time_bin"] = np.searchsorted([1, 10, 60], frame.elapsed_s)
        keys["mark_bin"] = np.searchsorted([0, 1, 3], frame.mark)
    order = np.arange(len(frame))
    for indexes in keys.groupby(list(keys), sort=False).indices.values():
        order[indexes] = rng.permutation(indexes)
    return order


def weekly_fit(past, current, fold, freeze, *, groups=None, out=OUT):
    if groups is None:
        groups = {"position": POSITION, "path": PATH, "context": CONTEXT}
    full = [c for group in groups.values() for c in group]
    sets = dict(SETS, full=full, shuffle=full)
    mature = past.entry_ns + MATURITY_NS
    cutoff = int(current.signal_ns.min())
    y_all = past.close_cash - past.hold_cash
    valid = past.eligible & np.isfinite(y_all) & (mature < cutoff)
    assert (mature[valid] < cutoff).all() and (past.loc[valid, "decision_ns"] < cutoff).all()
    train = past.loc[valid].reset_index(drop=True)
    y = y_all[valid].to_numpy()
    test = current.loc[current.eligible].reset_index(drop=True)
    features = test[full].astype(float)
    result = current[["origin_id", "fold_id", "decision_ns"]].copy()
    receipt = {"fold": fold, "fit_rows": len(train), "fit_cut_ns": cutoff,
               "last_possible_maturity_ns": int(mature[valid].max()), "offered": len(current),
               "eligible": len(test), "sum_y": float(y.sum())}
    permuted, stages = [], []
    fitted = {}
    for name, cols in sets.items():
        if name == "intercept":
            clf = float(y.mean())
        else:
            target = y
            if name == "shuffle":
                target = y.copy()
                rng = np.random.default_rng(3202 + fold)
                for ix in train.groupby(["week_of_signal", "side"]).indices.values():
                    target[ix] = rng.permutation(target[ix])
            clf = HistGradientBoostingRegressor(**PARAMS).fit(train[cols].to_numpy(float), target)
        x = features[cols].to_numpy()
        score = learned(clf, x)
        assert np.isfinite(score).all()
        result[f"score_{name}"] = np.nan
        result.loc[current.eligible, f"score_{name}"] = score
        fitted[name] = (cols, clf)
        if name != "full":
            continue
        actual = (test.close_cash - test.hold_cash).to_numpy()
        known = np.isfinite(actual)
        for i, estimate in enumerate(clf.staged_predict(x), start=1):
            if i in [1, 5, 15, PARAMS["max_iter"]]:
                stages.append(dict(fold=fold, iteration=i, n=int(known.sum()),
                                   sse=float(np.square(estimate[known] - actual[known]).sum())))
        for k, (group, names) in enumerate(groups.items()):
            loss, flip, shift = [], [], []
            for seed in range(3):
                order = conditional_order(test, group, np.random.default_rng(8430 + fold*16 + k*3 + seed))
                broken = features.copy()
                broken[names] = features.iloc[order][names].to_numpy()
                p = clf.predict(broken.to_numpy())
                loss.append(np.square(p[known]-actual[known]).sum() - np.square(score[known]-actual[known]).sum())
                flip.append(np.count_nonzero((p>0) != (score>0)))
                shift.append(np.abs(p-score).sum())
            permuted.append(dict(fold=fold, group=group, n=int(known.sum()), eligible=len(test),
                                 extra_sse=np.mean(loss), flipped=np.mean(flip), abs_shift=np.mean(shift)))
    if freeze:
        path = out/"model_frozen.joblib"
        joblib.dump(fitted, path)
        restored = joblib.load(path)
        for name, (cols, clf) in restored.items():
            np.testing.assert_array_equal(learned(clf, features[cols].to_numpy()),
                                          result.loc[current.eligible, f"score_{name}"])
    return result, receipt, permuted, stages


def summary(predictions, frame, period):
    df = frame.merge(predictions.drop(columns=["decision_ns","fold_id"]), on="origin_id", validate="one_to_one")
    df = df[df.eligible].copy()
    df["y"] = df.close_cash - df.hold_cash
    metrics, bins = [], []
    for name in SETS:
        key = f"score_{name}"
        score = df[key]
        assert np.isfinite(score).all()
        known = np.isfinite(df.y)
        selected = score > 0
        observed = df[known]
        s = observed[key].to_numpy()
        y = observed.y.to_numpy()
        rho = spearmanr(y,s).statistic if np.unique(s).size > 1 else np.nan
        metrics.append(dict(period=period, model=name, eligible=len(df), paired=int(known.sum()),
                            score_levels=score.nunique(), p10=score.quantile(.1), p90=score.quantile(.9),
                            close_pct=100*selected.mean(), close_unknown=int((selected&~known).sum()),
                            prevalence_positive=100*(y>0).mean(), actual_mean=y.mean(),
                            prediction_mean=s.mean(), mse=np.square(s-y).mean(), mae=np.abs(s-y).mean(), rho=rho,
                            paired_action_delta=float(y[s>0].sum()), paired_action_mean=float(y[s>0].mean()) if (s>0).any() else None))
        # Each week's empirical rank is for a descriptive audit only. Equal scores keep equal ranks.
        ranks = df.groupby("fold_id")[key].rank(pct=True, method="average")
        quartile = np.minimum(np.ceil(ranks*4),4).astype(int)
        for q in range(1,5):
            block = df[quartile.eq(q)]
            ok = block[block.y.notna()]
            bins.append(dict(period=period, model=name, quartile=q, eligible=len(block), paired=len(ok),
                             predicted=ok[key].mean(), observed=ok.y.mean(), median=ok.y.median(),
                             positive=(ok.y>0).mean() if len(ok) else np.nan))
    return metrics, bins


def run(out=OUT, reaction=False):
    history = pd.read_parquet(out/"origins.parquet")
    groups=json.loads((out/"features.json").read_text(encoding="utf-8-sig"))
    expected = {"position":POSITION, "path":PATH, "context":CONTEXT}
    if reaction:
        extra = {"reaction_sign","since_contact_s","contact_mark","contact_spread"}
        assert set(groups["context"]) == set(CONTEXT) | extra
        expected = dict(expected, context=groups["context"])
    assert groups == expected
    full = [c for group in groups.values() for c in group]
    history["week_of_signal"] = pd.to_datetime(history.signal_ns, unit="ns", utc=True).dt.strftime("%G-%V")
    outputs, cuts, permutations, stages = [], [], [], []
    for fold in range(45):
        is_forward = fold == 44
        if is_forward:
            forward = pd.read_parquet(out/"forward.parquet")
        test = forward if is_forward else history[history.fold_id == fold]
        train = history if is_forward else history[history.fold_id < fold]
        result, cut, noise, stage = weekly_fit(train, test, fold, is_forward, groups=groups, out=out)
        cuts.append(cut)
        permutations.extend(noise)
        stages.extend(stage)
        if is_forward:
            final = result
        else:
            outputs.append(result)
        if fold % 10 == 0:
            print("week",fold,"train",cut["fit_rows"],"eligible",cut["eligible"],flush=True)
    predictions = pd.concat(outputs,ignore_index=True)
    assert predictions.origin_id.is_unique and len(predictions)==44200 and len(final)==787
    assert history.fold_id.lt(44).all()
    metrics,bins=[],[]
    for name, pred, origin, period in [("predictions",predictions,history[history.fold_id>=0],"weekly"),
                                       ("forward_predictions",final,forward,"forward")]:
        file=out/(name+".parquet")
        pred.to_parquet(out/(name+".tmp.parquet"),index=False)
        (out/(name+".tmp.parquet")).replace(file)
        m,q=summary(pred,origin,period)
        metrics.extend(m)
        bins.extend(q)
    pd.DataFrame(metrics).to_csv(out/"model_metrics.csv",index=False)
    pd.DataFrame(bins).to_csv(out/"model_quartiles.csv",index=False)
    pd.DataFrame(cuts).to_csv(out/"model_cuts.csv",index=False)
    pd.DataFrame(permutations).to_csv(out/"model_permutations.csv",index=False)
    pd.DataFrame(stages).to_csv(out/"model_stage_loss.csv",index=False)
    sources = {f:hashlib.sha256((out/f).read_bytes()).hexdigest() for f in
               ["origins.parquet","forward.parquet","predictions.parquet","forward_predictions.parquet","model_frozen.joblib"]}
    (out/"model_receipt.json").write_text(json.dumps({"target":"close_cash - hold_cash",
          "sets":dict(SETS,full=full,shuffle=full), "params":PARAMS, "folds_including_transfer":len(cuts), "hashes":sources},indent=2))
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reaction", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(OUT/"reaction" if args.reaction else OUT, reaction=args.reaction)
