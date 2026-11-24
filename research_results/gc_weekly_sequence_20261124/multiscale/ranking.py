"""Distinguish within-regime rank, transfer of score magnitude, and monetary selection."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
import evaluate


def calibrate(score,y):
    def loss(params):
        b,s=params
        logits=b+s*score
        return (np.logaddexp(0,logits)-y*logits).mean()+.003*(b*b+(s-1)**2)
    return minimize(loss,[0.,1.],method="L-BFGS-B",bounds=[(-1,1),(0,3)]).x


def main():
    full=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    columns=["origin_id","fold_id","p_follow"]
    metrics=[];calibrated=[];economics=[]
    with threadpool_limits(1):
        for folder in sorted((HERE/"trained").iterdir()):
            path=folder/"predictions.parquet"
            if not path.exists():continue
            pred=pd.read_parquet(path,columns=columns)
            if len(pred)!=44200:continue
            g=full.merge(pred,on="origin_id",validate="one_to_one")
            g["observed_logit"]=logit(g.p_follow.clip(1e-6,1-1e-6))
            g["p_cal"]=np.nan
            g["past_frequency"]=np.nan
            for j in range(4,44):
                past=g[g.fold_id.between(max(0,j-8),j-1)&g.y_follow.notna()]
                current=g.fold_id.eq(j)
                prior=(past.y_follow.sum()+.5)/(len(past)+1)
                coef=calibrate(past.observed_logit.to_numpy(),past.y_follow.to_numpy())
                for _,ix in g[current].groupby("base").groups.items():
                    label=g.base.loc[ix[0]]
                    prev=past[past.base.eq(label)]
                    count=len(prev)
                    parent=80/(80+count)
                    local=parent*prior+(1-parent)*prev.y_follow.mean() if count else prior
                    a,b=calibrate(prev.observed_logit.to_numpy(),prev.y_follow.to_numpy()) if count>=80 and prev.y_follow.nunique()==2 else coef
                    a,b=parent*coef+(1-parent)*np.array([a,b])
                    g.loc[ix,"p_cal"]=expit(a+b*g.loc[ix,"observed_logit"])
                    g.loc[ix,"past_frequency"]=local
            held=g[g.common & g.fold_id.ge(4)].copy()
            known=held[held.y_follow.notna()]
            groups=known.groupby(["date","session_bucket","base","side"],dropna=False).indices
            wk=known.week.to_numpy()
            y=known.y_follow.to_numpy()
            raw_ll=None
            for score in ["p_follow","p_cal","past_frequency"]:
                s=known[score].to_numpy()
                ll=-np.log(np.where(y>0,s,1-s).clip(1e-6,1))
                weekly=pd.Series(ll,index=known.index).groupby(known.week).mean()
                if raw_ll is None:raw_ll=weekly
                delta=raw_ll-weekly
                lo,hi=evaluate.ci(delta)
                numer=denom=0.
                for ix in groups.values():
                    n=y[ix].sum()
                    pairs=n*(len(ix)-n)
                    if not pairs:continue
                    numer+=pairs*evaluate.auc(y[ix],s[ix]);denom+=pairs
                aucw=[evaluate.auc(y[wk==w],s[wk==w]) for w in np.unique(wk)]
                metrics.append(dict(model=folder.name,score=score,known=len(y),pooled=roc_auc_score(y,s),
                    matched=numer/denom,equal_week=np.nanmean(aucw),ll=weekly.mean(),
                    reduction=delta.mean(),lo=lo/len(weekly),hi=hi/len(weekly)))
                predicted=held[score].to_numpy()
                follow=np.where(predicted>=.5,1,-1)
                evaluate.summarize(held,follow,folder.name,"fixed40",score,economics)
            calibrated.append(held[["origin_id","fold_id","p_follow","p_cal","past_frequency"]].assign(model=folder.name))
    pd.DataFrame(metrics).to_csv(HERE/"ranking.csv",index=False)
    pd.DataFrame(economics).to_parquet(HERE/"calibrated_economics.parquet",index=False)
    pd.concat(calibrated).to_parquet(HERE/"calibrated.parquet",index=False)


if __name__=="__main__":main()
