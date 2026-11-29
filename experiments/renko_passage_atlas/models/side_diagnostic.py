"""Post hoc: separate the common opportunity signal from marginal long/short imbalance."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from evaluate import load
from train import BASE, OUT


def check(frame, forecast, folds, split):
    q=forecast.set_index("origin_id").loc[frame.origin_id]
    l=frame.long_state8_15.to_numpy();s=frame.short_state8_15.to_numpy()
    race=frame.race8_15.to_numpy()
    diff=(q.p_long-q.p_short).to_numpy()
    rows=[]
    fold,_=pd.factorize(folds,sort=True)
    length=len(np.unique(fold))
    blocks=4 if split=="weekly" else 1
    rng=np.random.default_rng(3307)
    draws=((rng.integers(0,length,(500,(length+blocks-1)//blocks))[:,:,None]+np.arange(blocks))
           %length).reshape(500,-1)[:,:length]
    both=(l=="HIT") & (s=="HIT")
    sole=((l=="HIT") & (s=="MISS")) | ((l=="MISS") & (s=="HIT"))
    for label,ids in [("known_first",np.isin(race,["LONG","SHORT"])),("both_hit",both),("one_hit",sole)]:
        y=(race[ids]=="LONG")
        score=diff[ids]
        if len(np.unique(y))<2:
            continue
        sims=[]
        for sample in draws:
            weights=np.bincount(sample,minlength=length)[fold[ids]]
            if len(np.unique(y[weights>0]))==2:
                sims.append(roc_auc_score(y,score,sample_weight=weights))
        lo,hi=np.quantile(sims,[.025,.975])
        rows.append(dict(split=split,subset=label,n=len(y),auc_difference=roc_auc_score(y,score),lo=lo,hi=hi,
                         rho_predictions=spearmanr(q.p_long,q.p_short).statistic))
    return rows


if __name__=="__main__":
    d,p=load()
    rows=check(d,p["map"],d.fold_id,"weekly")
    later=BASE/"forward"
    d=pd.read_parquet(later/"parent.parquet")[["origin_id","date"]].merge(
        pd.read_parquet(later/"paths.parquet")[["origin_id","long_state8_15","short_state8_15","race8_15"]],
        on="origin_id",validate="one_to_one")
    p=pd.read_parquet(OUT/"forward/predictions.parquet").query("model=='map'")
    rows+=check(d,p,d.date,"september")
    pd.DataFrame(rows).to_csv(OUT/"marginal_contrast.csv",index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
