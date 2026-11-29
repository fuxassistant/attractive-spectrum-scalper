"""Paired calendars, matched-seed variation and disclosed lookback-policy activity."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .dataset import OUT
from .robust_train import VARIANTS


def adjacent_bootstrap(values,start):
    d=values[:,0]-values[:,1];n=len(d)
    if not n:return {}
    point=dict(weeks=n,med_gain=np.median(values[:,0])-np.median(values[:,1]),mean_paired=d.mean(),
               median_paired=np.median(d))
    neighbors=np.flatnonzero((start[1:]-start[:-1]).days==7)
    if n<3 or not len(neighbors):return point
    rng=np.random.default_rng(111729)
    a=rng.choice(neighbors,(3000,(n+1)//2),replace=True)
    pick=np.stack((a,a+1),axis=-1).reshape(3000,-1)[:,:n]
    v=values[pick]
    b=np.median(v[:,:,0],axis=1)-np.median(v[:,:,1],axis=1)
    point.update(lo=np.quantile(b,.025),hi=np.quantile(b,.975),adjacent_week_pairs=len(neighbors))
    return point


def run():
    frames={kind:pd.concat([pd.read_csv(OUT/("robust_"+v+"_"+kind+".csv"),dtype={"seed":str}) for v in VARIANTS])
            for kind in ["accounts","daily","weekly","decisions"]}
    a=frames["accounts"]
    focus=["ret25_c4","select_median","select_lower"]
    a[a.rule.isin(focus)].to_csv(OUT/"robust_main_accounts.csv",index=False)
    w=frames["weekly"];dy=frames["daily"];out=[]
    for (seed,split,rule),part in w[w.rule.isin(focus)&w.full_calendar].groupby(["seed","split","rule"]):
        week=part.pivot(index="week",columns="variant",values="cash")
        day=dy[(dy.seed.eq(seed))&(dy.split.eq(split))&(dy.rule.eq(rule))].pivot(index="day",columns="variant",values="cash")
        for variant in VARIANTS[1:]:
            sub=week[[variant,"original"]].dropna().sort_index()
            paired=day[[variant,"original"]].dropna().sort_index()
            start=pd.to_datetime(sub.index.str.slice(0,10))
            row=adjacent_bootstrap(sub.to_numpy(),start)
            row.update(dict(seed=seed,split=split,rule=rule,variant=variant,known_paired_days=len(paired),
                       paired_day_sum=(paired[variant]-paired.original).sum(),paired_positive_days=((paired[variant]-paired.original)>1e-8).sum()))
            out.append(row)
    pd.DataFrame(out).to_csv(OUT/"robust_paired_calendar.csv",index=False)
    raw=pd.read_parquet(OUT/"paths.parquet")[["id","ret","pnl4","pnl_inf"]]
    q=[]
    for variant in VARIANTS:
        p=pd.read_parquet(OUT/("robust_"+variant+"_pred.parquet")).query("n==1").merge(raw,on="id",validate="many_to_one")
        for (seed,split),g in p.groupby(["seed","split"]):
            row=dict(variant=variant,seed=seed,split=split)
            for target,truth in [("returned",g.ret),("profit4",g.pnl4.gt(0).where(g.pnl4.notna()))]:
                ok=truth.notna();y=truth[ok].to_numpy(dtype=float);pr=g.loc[ok,target]
                row[target+"_brier"]=np.mean((y-pr)**2)
                row[target+"_auc"]=roc_auc_score(y,pr) if len(np.unique(y))==2 else np.nan
            row["uncapped_mean_bias"]=(g.uncapped-g.pnl_inf).mean()
            q.append(row)
    pd.DataFrame(q).to_csv(OUT/"robust_quality.csv",index=False)


if __name__=="__main__":run()
