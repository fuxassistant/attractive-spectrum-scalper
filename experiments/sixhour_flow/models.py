"""Strict-past ridge forecasts with daily sufficient statistics and weekly refreshes."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .features import OUT
from .panels import BASE,RENKO,FLOW,FLOW_SIGNED,RETURN_GEOM,RETURN_RE

TRAIN_END="2026-04-01"
DECAY=.5**(1/42)


def partition(day):
    if day<TRAIN_END: return "train"
    if day<"2026-06-01": return "cal"
    if day<="2026-09-01": return "test"
    return "sep"


def encode(f,cols):
    a=f[cols].to_numpy(dtype=float).copy()
    train=f.date.lt(TRAIN_END)
    keep=np.isfinite(a[train]).any(axis=0)
    a=a[:,keep]
    med=np.nanmedian(a[train],axis=0)
    missing=~np.isfinite(a)
    a=np.where(missing,med,a)
    lo,hi=np.quantile(a[train],[.002,.998],axis=0)
    a=np.clip(a,lo,hi)
    center=a[train].mean(axis=0)
    scale=a[train].std(axis=0)
    a=(a-center)/np.where(scale>.000001,scale,1.)
    flags=missing[:,missing[train].any(axis=0)]
    return np.column_stack([np.ones(len(f)),a,flags])


def ridge(stat):
    M=stat[:-1].copy()
    v=stat[-1]
    reg=.01*max(1.,M[0,0])
    M.flat[::len(v)+1]+=reg
    M[0,0]-=reg
    return np.linalg.solve(M,v)


def forecasts(X,f,y):
    dates=f.date.to_numpy()
    days,first=np.unique(dates,return_index=True)
    limits=np.r_[first,len(dates)]
    dim=X.shape[1]
    total=np.zeros((dim+1,dim))
    weighted=total.copy()
    predictions=np.full((len(f),3),np.nan)
    frozen=None
    last_week=None
    for i,day in enumerate(days):
        sl=slice(limits[i],limits[i+1])
        week=pd.Timestamp(day).to_period("W")
        if day>=TRAIN_END:
            if frozen is None: frozen=ridge(total)
            daily=ridge(weighted)
            if week!=last_week: weekly=daily.copy()
            predictions[sl]=X[sl]@np.column_stack((frozen,daily,weekly))
            last_week=week
        # Each label must already have matured before a different day's opening.
        if i+1<len(days) and np.max(f.maturity.to_numpy()[sl])>=f.decision_ns.iat[limits[i+1]]:
            raise ValueError("Unsettled outcome in a chronological update")
        good=np.isfinite(y[sl])
        x=X[sl][good]
        update=np.vstack((x.T@x,x.T@y[sl][good]))
        total+=update
        weighted=weighted*DECAY+update
    return predictions


def run():
    for name in ("grid60","grid9","return"):
        f=pd.read_parquet(OUT/(name+".parquet")).sort_values(["date","decision_ns","side"]).reset_index(drop=True)
        geom=BASE if name.startswith("grid") else RETURN_GEOM
        renko=RENKO if name.startswith("grid") else RETURN_RE
        tiers={"geometry":geom,"renko":geom+renko,"flow":geom+FLOW,"both":geom+renko+FLOW,
               "signed":geom+renko+FLOW+FLOW_SIGNED}
        targets=[("cash",np.clip(f.pay,-25,25)),("alt",np.clip(f.alt_pay,-25,25)),
                 ("reached",f.reached),("first",f.target_first)]
        if name.startswith("grid"):
            targets.extend([("room",np.log1p(f.room)),("loss",np.log1p(f.mae))])
        data=f[["uid","date","decision_ns","side","pay","end","alt_pay","alt_end","reached","target_first","maturity"]].copy()
        for tier,cols in tiers.items():
            X=encode(f,cols)
            for tag,y in targets:
                p=forecasts(X,f,y.to_numpy())
                for k,fit in enumerate(("frozen","day","week")):
                    data[f"{tier}_{tag}_{fit}"]=p[:,k]
        data["split"]=data.date.map(partition)
        if name.startswith("grid"): data[["room","mae"]]=f[["room","mae"]]
        data[data.split.ne("train")].to_parquet(OUT/(name+"_predictions.parquet"),index=False)
        print(name,len(data),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
