"""Train matched entry variants and inspect the location learner as trees accumulate."""
import json
from time import perf_counter
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from experiments.amplitude_player_v1 import learner as v1
from .context import OUT


def attach(ev, years):
    additions = pd.concat([pd.read_parquet(OUT/f"context_{y}.parquet") for y in years])
    return ev.merge(additions,on="event_id",sort=False,validate="1:1")


def run():
    train, tune = [v1.read_years(years,v1.EVENT_ROOT,v1.EXEC_ROOT) for years in (v1.FIT,v1.TUNE)]
    original = list(v1.ENTRY_FEATURES)
    train.entry = attach(train.entry,v1.FIT)
    tune.entry = attach(tune.entry,v1.TUNE)
    extra = pd.read_parquet(OUT/"context_2013.parquet").columns.drop("event_id").tolist()
    rows = []
    for label, cols in [("day",[c for c in extra if not c.startswith("vw_")]),("day_vwap",extra)]:
        dest = OUT/label
        dest.mkdir(exist_ok=True)
        t = perf_counter()
        # fit_bundle reads its configurable entry list when it creates the heads.
        with patch.object(v1,"ENTRY_FEATURES",original+cols):
            bundle, support = v1.fit_bundle(train,dest)
        fit_sec = perf_counter()-t
        calibration = v1.tune_bundle(bundle,tune,dest)
        path = dest/"model.joblib"
        joblib.dump(bundle,path,compress=2)
        v1.dump_json(dest/"freeze.json",dict(model_sha=v1.digest(path),features=cols,
            fit_seconds=fit_sec,fit_and_calibration_seconds=perf_counter()-t,
            support=support,calibration=calibration,fit_years=v1.FIT,tune_years=v1.TUNE))
        head = bundle["location"]
        x = v1.feature_matrix(tune.entry,bundle["entry_features"])
        aggregate = np.zeros((len(x),4))
        for n, tree in enumerate(head["model"].estimators_,1):
            aggregate += tree.predict(x)
            if n in (1,4,8,16,32,44):
                joint = (aggregate/n*head["sd"]+head["mean"]).clip(0,1)
                joint /= joint.sum(axis=1,keepdims=True)
                for k,p in enumerate((joint[:,2]+joint[:,3],joint[:,1]+joint[:,3])):
                    y = tune.location[:,k]
                    valid = (tune.years==2023)&np.isfinite(y)
                    rows.append(dict(variant=label,trees=n,target=["survival","return"][k],
                        auc=roc_auc_score(y[valid],p[valid]),brier=np.mean((y[valid]-p[valid])**2)))
        print(label,fit_sec,flush=True)
    pd.DataFrame(rows).to_csv(OUT/"tree_curve.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        run()
