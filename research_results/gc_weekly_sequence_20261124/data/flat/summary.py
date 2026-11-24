"""Week-paired uncertainty and calibration by actual mechanical scale for the weighting ablation."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent


def ci(values):
    x=np.asarray(values,float);n=len(x);rng=np.random.default_rng(21994)
    first=rng.integers(n,size=(4000,(n+3)//4))
    idx=((first[:,:,None]+np.arange(4))%n).reshape(len(first),-1)[:,:n]
    return np.quantile(np.nanmean(x[idx],axis=1),[.025,.975])


def main():
    d=pd.read_csv(HERE/"scores.csv",dtype={"fold":"str"})
    weekly=d[d.fold.ne("all")].copy();weekly["fold"]=weekly.fold.astype(int)
    rows=[]
    for (scope,scheme),s in weekly.groupby(["scope","weight"]):
        for old,new in [("p_balanced","p_flat"),("p_balanced_recent","p_flat_recent"),
                        ("p_flat","p_flat_recent"),("p_balanced","p_balanced_recent")]:
            for metric in ["auc","brier","logloss"]:
                p=s.pivot(index="fold",columns="head",values=metric)
                assert len(p)==44
                delta=p[new]-p[old]
                lo,hi=ci(delta)
                winners=(delta>0 if metric=="auc" else delta<0).sum()
                rows.append(dict(scope=scope,weight=scheme,base=old,alternative=new,metric=metric,
                                 equal_week_delta=delta.mean(),ci_low=lo,ci_high=hi,improved_weeks=winners,
                                 weeks=delta.notna().sum()))
    pd.DataFrame(rows).to_csv(HERE/"weekly_contrasts.csv",index=False)
    m=pd.read_parquet(HERE.parent/"meta.parquet",columns=["origin_id","scale","family","fold_id"])
    z=np.load(HERE.parent/"arrays.npz")
    m["y"]=z["y_break"]
    p=pd.read_parquet(HERE/"break_flat.parquet")
    ledger=pd.read_parquet(HERE.parent.parent/"evaluation/ledger.parquet",columns=["origin_id","common"])
    test=m[m.fold_id>=0].merge(p.drop(columns=["fold_id"]),on="origin_id",validate="one_to_one").merge(ledger,on="origin_id",validate="one_to_one")
    stats=[]
    for scope,pop in [("all_fixed",test),("common",test[test.common])]:
        for (scale,family),g in pop.dropna(subset=["y"]).groupby(["scale","family"]):
            for head in ["p_balanced","p_flat","p_balanced_recent","p_flat_recent"]:
                q=g[head].to_numpy();y=g.y.to_numpy()
                stats.append(dict(scope=scope,scale=scale,family=family,head=head,n=len(q),actual=y.mean(),
                    forecast=q.mean(),brier=np.mean((q-y)**2),auc=roc_auc_score(y,q)))
    pd.DataFrame(stats).to_csv(HERE/"by_mechanic.csv",index=False)
    print(d[(d.fold=="all")&(d.scope=="all_fixed")][["weight","head","mean_y","mean_p","auc","brier"]].round(5).to_string(index=False))


if __name__=="__main__":main()
