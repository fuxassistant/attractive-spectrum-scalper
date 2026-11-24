"""How much of corridor recognition survives when the predictable part of the rolling window is held fixed?"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from . import corridor_state, zone_models
from .build import write_json
from .profit_search import FOLDS

NS = 1_000_000_000
HALF = 180
HORIZON = 360


def compatibility(lo, hi, new_lo, new_hi):
    width = hi - lo
    new_width = new_hi - new_lo
    intersection = max(0., min(hi, new_hi) - max(lo, new_lo))
    union = max(hi, new_hi) - min(lo, new_lo)
    iou = intersection / max(union, .1)
    offset = (new_lo + new_hi - lo - hi) / (2 * width)
    ratio = new_width / width
    return iou, offset, ratio, bool(new_width >= .50 - 1e-8 and iou >= .50 and abs(offset) <= .50 and .55 <= ratio <= 1.80)


def path_measures(mid, lo, hi, slope):
    # All samples used in the response lie strictly after the original decision clock.
    elapsed = np.arange(1, len(mid) + 1)
    z = (mid - lo - elapsed * slope) / (hi - lo)
    lower = (-.15 <= z) & (z <= .15)
    upper = (.85 <= z) & (z <= 1.15)
    edge = np.where(lower, -1, np.where(upper, 1, 0))
    visits = edge[edge != 0]
    transitions = np.count_nonzero(visits[1:] != visits[:-1])
    return int(transitions >= 1), int(transitions >= 2), float(np.mean((z >= 0) & (z <= 1)))


def extract(corpus, snapshots):
    rows = []
    for date, group in snapshots.groupby("date"):
        day = episodes.load_native(date)
        midnight = pd.Timestamp(date, tz="UTC").value
        with np.load(corpus / (date + ".npz")) as item:
            times, edges = item["time"], item["edges"][:, 1]
        grid = midnight + np.arange((times[-1] - midnight) // NS + HORIZON + 1, dtype=np.int64) * NS
        lookup = np.searchsorted(day.t_ns, grid, side="right") - 1
        index = lookup.clip(0, len(day.t_ns) - 1)
        observed_mid = (day.bid[index] + day.ask[index]) * .5
        for rec in group.itertuples():
            i = rec.clock_index
            sec = int((rec.origin - midnight) // NS)
            shape = int(rec.tilted)
            lo, hi = edges[i, shape]
            slope = rec.slope_half_w * (hi - lo) / HALF
            # At t+3m the *formation* for a 6m organizer is [t-3m,t). Its prices are already known.
            formation = observed_mid[sec-HALF:sec]
            fake = np.r_[formation, np.full(HALF + 1, formation[-1])]
            pred_lo, pred_hi, _ = corridor_state.features(fake, 0., bool(shape))
            iou, off, ratio, gate = compatibility(lo + HALF*slope, hi + HALF*slope, pred_lo, pred_hi)
            future_quote = i+1 < len(times) and np.isfinite(edges[i+1, shape, 0])
            if future_quote and not np.allclose([pred_lo, pred_hi], edges[i+1, shape], atol=1e-8, rtol=0.):
                raise AssertionError("Prefix-derived next formation changed when the future tape was revealed")
            end = sec + HORIZON
            complete = (lookup[sec] >= 0 and day.t_ns[-1] >= grid[end] and
                        day.segment[index[sec]] == day.segment[index[end]] and grid[end] - day.t_ns[index[end]] <= 5*NS)
            turn, roundtrip, inside = path_measures(observed_mid[sec+1:end+1], lo, hi, slope) if complete else (np.nan,)*3
            rows.append((date, rec.origin, shape, iou, off, ratio, gate, future_quote, turn, roundtrip, inside))
    return pd.DataFrame(rows, columns=["date","origin","tilted","pred_iou","pred_offset","pred_ratio","prefix_gate",
                                       "next_frame_admissible","future_turn","future_roundtrip","future_inside_fraction"])


def evaluate(data):
    results, cash = [], []
    metrics = ["geometry", "geometry_gate", "geometry_overlap", "history", "history_overlap"]
    gate_columns = ["pred_iou", "pred_offset", "pred_ratio", "prefix_gate"]
    point = data.remaining_observed_s.ge(HORIZON)
    data["survive"] = point.astype(float).where(point | data.end_observed)
    data["future_in_range"] = data.future_inside_fraction.ge(.75).astype(float).where(data.future_inside_fraction.notna())
    for shape, z in data.groupby("tilted"):
        z = z.reset_index(drop=True)
        for target in ["survive", "future_turn", "future_roundtrip", "future_in_range"]:
            for conditioned in [False, True]:
                subset = z.prefix_gate if conditioned else np.ones(len(z), dtype=bool)
                for rep in metrics:
                    features = list(zone_models.FEATURES["local_history" if rep.startswith("history") else "geometry"])
                    if rep.endswith("_gate"):
                        features += ["prefix_gate"]
                    if rep.endswith("_overlap"):
                        features += gate_columns
                    x = z[features].to_numpy(dtype=np.float32)
                    for lo, hi in FOLDS:
                        fit = (z.date < lo) & subset & z[target].notna()
                        test = (z.date >= lo) & (z.date < hi) & subset
                        known = z.loc[test, target].notna().to_numpy()
                        y = z.loc[test, target].to_numpy()[known]
                        if not len(y) or not fit.any():
                            continue
                        if z.loc[fit,target].nunique() < 2:
                            prob = np.repeat(z.loc[fit,target].mean(), test.sum())
                            threshold = prob[0]
                        else:
                            clf = CatBoostClassifier(depth=4, iterations=120, learning_rate=.055, l2_leaf_reg=9,
                                     thread_count=1, verbose=False, allow_writing_files=False, random_seed=947)
                            counts = z.loc[fit].groupby("date").date.transform("size").to_numpy()
                            w = 1. / counts
                            clf.fit(x[fit], z.loc[fit,target], sample_weight=w/w.mean())
                            prob = clf.predict_proba(x[test], thread_count=1)[:,1]
                            threshold = np.quantile(clf.predict_proba(x[fit], thread_count=1)[:,1], .90)
                        p = prob[known]
                        unique = np.unique(y)
                        key = dict(tilted=bool(shape), target=target, prefix_pass_only=conditioned, features=rep, month=lo)
                        results.append(dict(**key, n=len(y), positive=int(y.sum()), prevalence=float(y.mean()), mean_pred=float(p.mean()),
                                            auc=roc_auc_score(y,p) if len(unique)>1 else np.nan,
                                            ap=average_precision_score(y,p) if y.any() else np.nan, brier=brier_score_loss(y,p)))
                        take = prob > threshold
                        valid = z.loc[test].copy()
                        valid["order"]=take; valid["fill"]=take & valid.reference_status.eq(1)
                        valid["unknown"]=take & valid.reference_status.eq(2)
                        valid["money"]=valid.reference_net.where(take,0.)
                        for date, group in valid.groupby("date"):
                            cash.append(dict(**key, date=date, orders=int(group.order.sum()), fills=int(group.fill.sum()),
                                             unknown=int(group.unknown.sum()), money_per_account=group.money.sum()/4))
    return pd.DataFrame(results), pd.DataFrame(cash)


def run(corpus, zones, out):
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"protocol.json",dict(source=sha256(Path(__file__)), corpus=sha256(corpus/"complete.json"),
        zone_source=sha256(zones/"receipt.json"), scope="development only, 6m organizer on 3m grid, strict future path samples at seconds +1..+360",
        goals=["original object survives 6m","visits opposite edges","visits opposite edge and returns","at least 75% inside"],
        edge_bands=[[-.15,.15],[.85,1.15]], cash="same near reclaim, train 90th percentile gate; four separate 12 minute accounts"))
    z = pd.read_parquet(zones/"zone_snapshots.parquet")
    z = z[z.scale.eq(360)].copy()
    if max(z.date)>="2026-03-01":raise ValueError("Development cutoff exceeded")
    pre = extract(corpus,z)
    pre.to_parquet(out/"prefix_and_path.parquet",index=False)
    df=z.merge(pre,on=["date","origin","tilted"],validate="one_to_one")
    if (df.remaining_observed_s.ge(HORIZON) & ~df.prefix_gate).any():
        raise AssertionError("Observed survival outside its mechanically possible gate")
    metrics, cash=evaluate(df)
    metrics.to_csv(out/"folds.csv",index=False);cash.to_csv(out/"cash_daily.csv",index=False)
    summary=metrics.groupby(["tilted","target","prefix_pass_only","features"],as_index=False).agg(
        known=("n","sum"),pos=("positive","sum"),auc=("auc","mean"),ap=("ap","mean"),brier=("brier","mean"))
    summary.to_csv(out/"summary.csv",index=False)
    write_json(out/"receipt.json",dict(snapshot_rows=len(df),dates=df.date.nunique(),known_next_frames=int(df.next_frame_admissible.sum()),
                gate_pass=int(df.prefix_gate.sum()), geometric_exceptions=0, unknown_future_path=int(df.future_turn.isna().sum()),
                folds=sha256(out/"folds.csv"),summary=sha256(out/"summary.csv")))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    for k in ["corpus","zones","out"]:arg.add_argument(k,type=Path)
    args=arg.parse_args();run(args.corpus,args.zones,args.out)
