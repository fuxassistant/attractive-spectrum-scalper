"""Forecast where price settles by the original 90-minute deadline, even after the first reaction."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.poi_route_risk.prepare import CACHE, NS
from .build import LAGS, OUT


CLASSES = ["BACK", "FORWARD", "INSIDE", "MIXED"]


def occupancy(path):
    if len(path) != 300 or not np.isfinite(path).all():
        return "UNKNOWN"
    for label, mask in (("FORWARD", path > 1.), ("BACK", path < -1.), ("INSIDE", np.abs(path) <= 1.)):
        if mask.sum() >= 240:
            return label
    return "MIXED"


def observations(day, rows):
    s = pd.read_parquet(CACHE/day/"seconds.parquet")
    t, seg = s.t.to_numpy(), s.seg.to_numpy()
    price = (s.bid.to_numpy()+s.ask.to_numpy())/2
    volume = s.volume300.to_numpy()
    anchors = {x:s[f"vw{x}"].to_numpy() for x in (60,300,1800)}
    sigma = s.sd300.to_numpy()
    out = []
    for r in rows.itertuples(index=False):
        labels = {}
        for horizon in (60,90):
            due = r.origin_ns + horizon*60*NS
            end = t.searchsorted(due,"right")
            full = due <= t[-1] and end >= 300 and t[end-1] == due//NS*NS and seg[end-1] == r.seg
            path = (price[end-300:end]-r.b_center)*r.side if full else []
            labels[f"state{horizon}"] = occupancy(path)
        for lag in LAGS:
            stamp = r.origin_ns + lag*60*NS
            i = t.searchsorted(stamp,"right")-1
            if stamp>t[-1] or i<300 or seg[i]!=r.seg:
                break
            current = price[i]
            dist = (current-r.b_center)*r.side
            known_first = 0
            if 0 < r.event_ns <= stamp:
                known_first = {"CONTINUE":1,"RETURN":-1}.get(r.outcome,0)
            record = dict(episode_id=r.episode_id, split=r.split,date=day,selected=r.selected,
                          checkpoint_ns=stamp,lag_min=lag, side=r.side, known_first=known_first,
                          risk=r.structural_r, target=(r.c_center-r.b_center)*r.side,
                          displacement=dist, local_sigma=sigma[i], volume300=volume[i],**labels)
            if seg[i-299]==r.seg:
                signed = (price[i-299:i+1]-r.b_center)*r.side
                record.update(net_5min=signed[-1]-signed[0], span_5min=np.ptp(signed),
                              near_5min=np.mean(np.abs(signed)<=1), above_5min=np.mean(signed>1))
            for key, vw in anchors.items():
                record[f"vwap_gap{key}"] = (current-vw[i])*r.side
                record[f"vwap_slope{key}"] = (vw[i]-vw[i-60])*r.side if seg[i-60]==r.seg else np.nan
            out.append(record)
    return out


def main():
    eps = pd.read_parquet(OUT/"episodes.parquet")
    records = [r for day,g in eps.groupby("date") for r in observations(day,g)]
    x = pd.DataFrame(records)
    checkpoints = pd.read_parquet(OUT/"checkpoints.parquet")
    memory = [k for k in checkpoints if k.startswith("x_b_") or k.startswith("x_r") and k.endswith("direction")]
    x = x.merge(checkpoints.loc[checkpoints.lag_min.eq(0),["episode_id",*memory]],validate="many_to_one",on="episode_id")
    first = x[x.lag_min.eq(0)].merge(eps[["episode_id","outcome","event_ns"]],on="episode_id",validate="one_to_one")
    first.groupby(["split","selected","outcome","state60","state90"]).size().rename("n").to_csv(OUT/"persistent_outcomes.csv")
    geometry = ["lag_min","side","risk","target","known_first"]
    location = [*geometry,"displacement","local_sigma"]
    rich = [*location,"volume300","net_5min","span_5min","near_5min","above_5min",
            *(k for k in x if k.startswith("vwap_")),*memory]
    train = x.split.eq("train") & x.state90.ne("UNKNOWN")
    future = x[~x.split.eq("train")].copy()
    results = []
    for arm, features in (("first_reaction",geometry),("current_location",location),("late_evidence",rich)):
        model = HistGradientBoostingClassifier(max_iter=16,max_leaf_nodes=7,min_samples_leaf=75,
                   learning_rate=.12,l2_regularization=2.,early_stopping=False,random_state=9012)
        with threadpool_limits(2):
            model.fit(x.loc[train,features], x.loc[train,"state90"])
            probs = pd.DataFrame(model.predict_proba(future[features]),index=future.index,columns=model.classes_)
        probs = probs.reindex(columns=CLASSES,fill_value=0)
        score = future[["episode_id","date","split","selected","checkpoint_ns","lag_min","state90","known_first"]].copy()
        score["arm"] = arm
        for label in CLASSES:
            score["p_"+label.lower()] = probs[label]
        actual = pd.Categorical(score.state90,categories=CLASSES).codes
        values = probs.to_numpy()[np.arange(len(score)), actual]
        score["loss"] = np.where(actual>=0,-np.log(np.maximum(1e-12,values)),np.nan)
        results.append(score)
    df = pd.concat(results,ignore_index=True)
    df[df.arm=="late_evidence"].to_parquet(OUT/"late_predictions.parquet", index=False)
    df.groupby(["arm","split","selected","lag_min"]).agg(n=("loss","count"),all_rows=("loss","size"),
                                                       logloss=("loss","mean")).to_csv(OUT/"late_scores.csv")
    df.to_parquet(OUT/"late_comparison.parquet",index=False)
    print("Episodes",len(first),"decisions",len(x),"known late classes",first.state90.value_counts().to_dict())


if __name__=="__main__":
    main()
