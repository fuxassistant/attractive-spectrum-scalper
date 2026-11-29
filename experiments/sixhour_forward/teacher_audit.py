"""Reliability, incremental value and week-block uncertainty for the pre-GC physical teacher."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .gc_scale import DEST
from .scaled_eval import data


def interval(x):
    date=pd.to_datetime(x.day)
    week=(date-pd.to_timedelta(date.dt.weekday,unit="D")).dt.strftime("%Y-%m-%d")
    agg=x.groupby(week).delta.agg(["sum","count"]).to_numpy()
    n=len(agg)
    if n<6:return np.nan,np.nan,n
    rng=np.random.default_rng(409482)
    starts=rng.integers(0,n,size=(3000,(n+1)//2))
    ix=((starts[:,:,None]+np.arange(2))%n).reshape(len(starts),-1)[:,:n]
    portions=agg[ix].sum(axis=1)
    lo,hi=np.quantile(portions[:,0]/portions[:,1],[.025,.975])
    return lo,hi,n


def run():
    root=DEST/"m1_teacher"
    pred=pd.read_parquet(root/"gc_predictions.parquet").pivot(index="id",columns="model",values="prob").reset_index()
    scores=pd.read_parquet(DEST/"scores.parquet").query("bank=='clock' and scale=='prior_median_range'")
    _,o,_=data()
    f=scores.drop(columns=["geometry"]).merge(pred,on="id",validate="one_to_one").merge(
        o.query("scale=='prior_median_range' and policy_stop=='units4'"),on=["id","scale"],validate="one_to_one")
    f=f[f.outcome>=0].copy()
    f["y"]=f.outcome.eq(1).astype(int)
    f["fair_formula"]=4/(4+f.remain.clip(lower=.01))
    early=pd.read_parquet(root/"spot_training.parquet")
    f["spot_prior"]=early.loc[early.target>=0,"target"].mean()
    tests=[];bins=[]
    for era,p in f.groupby("period"):
        for name,against in [("geometry","fair_formula"),("geometry","spot_prior"),("motion","geometry"),("motion","spot_prior")]:
            v=p.assign(delta=(p[against]-p.y)**2-(p[name]-p.y)**2)
            lo,hi,n=interval(v)
            tests.append(dict(period=era,model=name,reference=against,n=len(p),weeks=n,auc=roc_auc_score(p.y,p[name]),
                              mean_brier_gain=v.delta.mean(),block_low=lo,block_high=hi))
        for key,h in p.groupby(pd.cut(p.motion,[-np.inf,.3,.5,.7,np.inf],right=False),observed=True):
            bins.append(dict(period=era,probability_band=str(key),n=len(h),pred=h.motion.mean(),observed=h.y.mean(),
                             mean_chart_target_usd=(h.remain*h.unit).mean(),
                             mean_cash=h.pnl.mean(),median_cash=h.pnl.median(),net_observations=h.pnl.sum(),
                             cash_positive=h.pnl.gt(0).mean()))
    pd.DataFrame(tests).to_csv(root/"incremental_brier.csv",index=False)
    pd.DataFrame(bins).to_csv(root/"reliability.csv",index=False)


if __name__=="__main__":run()
