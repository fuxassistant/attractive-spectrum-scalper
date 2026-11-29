"""Measure the information in the auxiliary GRU head beyond unequal POI distances."""
import argparse
from datetime import datetime,timezone
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .legacy import RESULT


def run(key):
    out=RESULT/key
    f=pd.read_parquet(out/"value_forecasts.parquet")
    f=f[f.phase.gt(0)&f.target.isin([-1,1])&f.above.gt(0)&f.below.gt(0)].copy()
    f["day"]=pd.to_datetime(f.available_ms,unit="ms").dt.normalize()
    f["week"]=f.day.dt.to_period("W-SUN").dt.start_time
    f["ratio"]=np.log(f.below/f.above).clip(-10,10)
    f["q"]=np.log(np.clip(f.route_up,1e-5,1-1e-5)/np.clip(1-f.route_up,1e-5,1-1e-5)).clip(-10,10)
    f["response"]=f.target.gt(0).astype(int)
    rows=[]
    weekly=f[f.day.ge("2025-07-01")]
    for week,group in weekly.groupby("week"):
        cutoff=week.value//1000000
        train=f[(f.target_known<cutoff)&(f.available_ms>=cutoff-180*86400000)]
        assert train.target_known.max()<group.available_ms.min()
        counts=train.groupby("day").response.transform("size")
        weights=len(train)/train.day.nunique()/counts.to_numpy()
        forecast=group[["day","week","ratio","response","available_ms","target_known"]].copy()
        for model,cols in (("geometry",["ratio"]),("extra",["ratio","q"])):
            fit=LogisticRegression(C=.5,max_iter=100).fit(train[cols],train.response,sample_weight=weights)
            forecast[model]=fit.predict_proba(group[cols])[:,1]
        rows.append(forecast)
    p=pd.concat(rows,ignore_index=True)
    p.to_parquet(out/"route_calibration_predictions.parquet",index=False)
    stats=[]
    rng=np.random.default_rng(24317)
    for limit in (1.10,1.25,2.,np.inf):
        cand=p[p.ratio.abs()<=np.log(limit)]
        for scope,g in [("all",cand)]+list(cand.groupby(cand.day.dt.year)):
            if g.empty:
                continue
            y=g.response.to_numpy()
            loss_base=(g.geometry.to_numpy()-y)**2
            loss_extra=(g.extra.to_numpy()-y)**2
            loss=pd.Series(loss_base-loss_extra,index=g.week).groupby(level=0).mean()
            v=loss.to_numpy()
            idx=rng.integers(0,len(v)-1,size=(2000,(len(v)+1)//2))
            blocks=np.stack([idx,idx+1],axis=2).reshape(2000,-1)[:,:len(v)]
            samples=v[blocks].mean(axis=1)
            stats.append(dict(scope=scope,ratio_max=limit,n=len(y),weeks=len(v),upper_fraction=y.mean(),
                geometry_auc=roc_auc_score(y,g.geometry),extra_auc=roc_auc_score(y,g.extra),
                geometry_brier=loss_base.mean(),extra_brier=loss_extra.mean(),equal_week_gain=v.mean(),
                gain_lower=np.quantile(samples,.025),gain_upper=np.quantile(samples,.975),
                extra_weeks_better=(v>0).sum(),extra_correct=((g.extra>.5).to_numpy()==y).mean()))
    pd.DataFrame(stats).to_csv(out/"route_calibration.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    due=datetime.fromisoformat(p.parse_args().until)
    for key in ("seed31_oneway0.1","seed31_oneway0.225","correctday_seed31_oneway0.225"):
        while not (RESULT/key/"value_forecasts.parquet").is_file() and datetime.now(timezone.utc)<due:
            time.sleep(30)
        if datetime.now(timezone.utc)<due:
            with threadpool_limits(limits=1):
                run(key)
