"""Follow B for the full 90 minutes; diagnose and forecast departures after friction."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from numba import njit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .build import CACHE, HORIZON, NS, OUT, SCALES, PlaceHistory, snapshot, unique_parents


@njit(cache=True)
def runs(flags):
    visits = []
    active = -1
    since = 0
    for i, state in enumerate(flags):
        if state < 0:
            if active >= 0:
                visits.append((active, i))
            active, since = -1, 0
        elif active < 0:
            since = since + 1 if state == 1 else 0
            if since == 30:
                active, since = i, 0
        else:
            since = since + 1 if state == 0 else 0
            if since == 30:
                visits.append((active, i))
                active, since = -1, 0
    if active >= 0:
        visits.append((active, len(flags)))
    table = np.empty((len(visits), 2), dtype=np.int64)
    for k, pair in enumerate(visits):
        table[k] = pair
    return table


def release(relative, start, end, next_visit, complete):
    """Strictly future 30-print excursion, competing against the next established visit."""
    ahead = relative[start+1:min(end+1,next_visit+1)]
    if len(ahead)>=30:
        forw = np.convolve((ahead>=1.5).astype(int), np.ones(30,int), mode="valid")
        back = np.convolve((ahead<=-1.5).astype(int), np.ones(30,int), mode="valid")
        winners = np.flatnonzero((forw==30)|(back==30))
        if len(winners):
            i = winners[0]
            return ("FORWARD" if forw[i]==30 else "BACK"), int(start+30+i)
    if next_visit<=end:
        return "NEW_VISIT", int(next_visit)
    return ("NO_RELEASE",int(end)) if complete else ("UNKNOWN",-1)


def common_state(mid, seg):
    p = pd.Series(mid)
    recent = p.rolling(60).max()-p.rolling(60).min()
    broad = p.rolling(300).max()-p.rolling(300).min()
    length = p.diff().abs().rolling(59).sum()
    eff = p.diff(59).abs().div(length.where(length!=0)).where(length!=0,0.)
    valid = np.r_[np.zeros(299,bool), (seg[299:]==seg[:-299])&(seg[299:]>=0)]
    return valid, ((eff<=.22)&(recent<=.60*broad)).to_numpy()


def inspect_day(args):
    day, previous, parents = args
    folder = CACHE/day
    s = pd.read_parquet(folder/"seconds.parquet")
    z = pd.read_parquet(folder/"zones.parquet")
    bricks = pd.read_parquet(folder/"bricks.parquet")
    history_s = s[["t","seg","bid","ask"]]
    if previous:
        prev = CACHE/previous
        old = pd.read_parquet(prev/"seconds.parquet",columns=list(history_s.columns))
        old["seg"] = np.where(old.seg>=0,old.seg+100_000_000,-1)
        history_s = pd.concat([old,history_s],ignore_index=True)
        z = pd.concat([pd.read_parquet(prev/"zones.parquet"),z],ignore_index=True)
    history = PlaceHistory(history_s,z)
    t, seg = s.t.to_numpy(), s.seg.to_numpy()
    mid = (s.bid.to_numpy()+s.ask.to_numpy())/2
    valid, compressed = common_state(mid, seg)
    grids = {sc:tuple(bricks.loc[bricks.sc==sc,k].to_numpy() for k in ("t","seg","di","batch")) for sc in SCALES}
    visits, recs = [], []
    for b, group in parents.groupby("target_zone"):
        abs_near = np.abs(mid-b)<=1.
        near = np.r_[0, abs_near.astype(int).cumsum()]
        dwelling = np.r_[np.zeros(59,bool), near[60:]-near[:-60]>=30]
        flags = np.where(valid, (dwelling&compressed).astype("int8"), -1)
        periods = runs(flags)
        for p in group.itertuples():
            idx = t.searchsorted(p.exit_ns,side="right")-1
            assert seg[idx]==p.seg
            end = t.searchsorted(p.exit_ns+HORIZON,side="right")-1
            bad = np.flatnonzero(seg[idx:end+1]!=p.seg)
            if len(bad):
                end = idx+bad[0]-1
            complete = t[end]==(p.exit_ns+HORIZON)//NS*NS
            active = periods[(periods[:,1]>idx)&(periods[:,0]<=end)]
            meta = dict(episode_id=p.episode_id,date=day,split=p.split,selected=p.selected,side=p.side,
                        origin_ns=p.exit_ns,b_center=b)
            recs.append(dict(meta,visits=len(active),complete=complete,observed_s=(t[end]-t[idx])/NS))
            relative = (mid-b)*p.side
            for k,(start,stop) in enumerate(active):
                i = max(start,idx)
                when = int(p.exit_ns if i==idx else t[i])
                next_visit = int(active[k+1,0]) if k+1<len(active) else len(t)
                fate, at = release(relative,i,end,next_visit,complete)
                duration_known = stop<=end
                item = dict(meta,visit=k+1,visit_ns=when,lag_min=(when-p.exit_ns)/(60*NS),
                            active_at_origin=start<=idx,age_sec=(when-t[start])/NS,
                            end_known=duration_known,observed_active_sec=max(0.,(t[min(end,stop)]-when)/NS),
                            release=fate,release_ns=int(t[at]) if at>=0 else -1)
                if k==0:
                    item.update(snapshot(s,t,seg,mid,grids,history,p,when,i,b,np.nan))
                visits.append(item)
    return visits,recs


RELEASE_CLASSES = ["BACK","FORWARD","OTHER"]


def predict_first(visits):
    f = visits[visits.visit.eq(1)&visits.release.ne("UNKNOWN")].copy()
    f["y"] = f.release.where(f.release.isin(RELEASE_CLASSES), "OTHER")
    simple = ["lag_min","age_sec","x_dist_return","x_risk","x_spread","x_range300","x_move60"]
    rich = [k for k in f if k.startswith("x_") and k not in ("x_dist_c","x_c_minus_b")]
    no_place = [k for k in rich if not k.startswith("x_b_")]
    tr = f.split.eq("train")
    preds, scores = [], []
    frozen = {}
    for name,columns in (("train_prior",[]),("geometry",simple),("rich_logit",simple+rich),
                         ("no_place_trees16",simple+no_place),
                         ("rich_trees8",simple+rich),("rich_trees16",simple+rich)):
        keys = list(dict.fromkeys(columns))
        if keys:
            x = f[keys]
            if "trees" in name:
                n = 8 if name.endswith("8") else 16
                clf = HistGradientBoostingClassifier(max_iter=n,max_leaf_nodes=7,min_samples_leaf=35,
                                                      learning_rate=.1,l2_regularization=1.,early_stopping=False)
            else:
                clf = make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                                    LogisticRegression(C=.025,max_iter=500))
            with threadpool_limits(2):
                clf.fit(x.loc[tr],f.loc[tr,"y"])
                assert list(clf.classes_) == RELEASE_CLASSES
                prob = clf.predict_proba(x)
            frozen[name] = dict(columns=keys,model=clf)
        else:
            prior = f.loc[tr,"y"].value_counts(normalize=True).reindex(RELEASE_CLASSES)
            prob = np.tile(prior.to_numpy(),(len(f),1))
            frozen[name] = dict(columns=keys,prior=prior.to_list())
        temp = f[["episode_id","date","split","selected","lag_min","y"]].copy()
        temp["model"] = name
        for i, result in enumerate(RELEASE_CLASSES):
            temp["p_"+result] = prob[:,i]
        preds.append(temp)
        for phase in ("cal","test"):
            for selected in (0,1):
                keep = f.split.eq(phase) & (f.selected if selected else True)
                truth = f.loc[keep,"y"]
                arr = prob[keep]
                bintruth = truth.to_numpy()[:,None]==RELEASE_CLASSES
                scores.append(dict(model=name,split=phase,actual_selection=selected,n=len(truth),days=f[keep].date.nunique(),
                                   logloss=log_loss(truth,arr,labels=RELEASE_CLASSES),
                                   brier=((bintruth-arr)**2).sum(axis=1).mean()))
    return pd.concat(preds,ignore_index=True),pd.DataFrame(scores),frozen


def paired_scores(pred):
    """Log-loss differences, resampling trading days with replacement on matched first visits."""
    test = pred[pred.split.eq("test")].copy()
    test["loss"] = -np.log(np.select([test.y.eq(k) for k in RELEASE_CLASSES],
                                     [test["p_"+k] for k in RELEASE_CLASSES]))
    records = []
    for selected in (False,True):
        pop = test[test.selected] if selected else test
        x = pop.pivot(index=["date","episode_id"],columns="model",values="loss")
        for a,b in (("geometry","train_prior"),("rich_trees16","geometry"),
                    ("rich_trees16","no_place_trees16")):
            diff = x[a]-x[b]
            daily = diff.groupby("date").agg(["sum","count"])
            pick = np.random.default_rng(18325).integers(len(daily),size=(2500,len(daily)))
            mean = daily["sum"].to_numpy()[pick].sum(axis=1)/daily["count"].to_numpy()[pick].sum(axis=1)
            lo,hi = np.quantile(mean,[.025,.975])
            records.append(dict(actual_selection=selected,model=a,control=b,difference=diff.mean(),lo=lo,hi=hi))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    parents,_ = unique_parents()
    previous = {r["date"]:r["previous"] for r in json.loads((CACHE.parent/"sources.json").read_text())}
    groups = [(day,previous[day],g) for day,g in parents.groupby("date",sort=True)]
    visits,census = [],[]
    with ProcessPoolExecutor(args.workers) as proc:
        for i,(v,c) in enumerate(proc.map(inspect_day,groups)):
            if v:
                visits.append(pd.DataFrame(v))
            census.append(pd.DataFrame(c))
            if (i+1)%50==0:
                print(i+1,flush=True)
    vis = pd.concat(visits,ignore_index=True)
    cen = pd.concat(census,ignore_index=True)
    assert cen.visits.sum()==len(vis) and len(cen)==len(parents)
    vis.to_parquet(OUT/"visits.parquet",index=False,compression="zstd")
    cen.to_parquet(OUT/"visit_coverage.parquet",index=False)
    preds,scores,frozen = predict_first(vis)
    joblib.dump(dict(classes=RELEASE_CLASSES,variants=frozen),OUT/"visit_models.joblib")
    preds.to_parquet(OUT/"visit_forecasts.parquet",index=False)
    scores.to_csv(OUT/"visit_scores.csv",index=False)
    paired_scores(preds).to_csv(OUT/"visit_paired.csv",index=False)
    vis.groupby(["split","selected","visit","release"]).size().rename("n").to_csv(OUT/"visit_releases.csv")
    print(cen.groupby("split").visits.agg(["count","sum"]).to_string())


if __name__=="__main__":
    main()
