"""Disentangle near-term movement probability, direction, duration and tradable marks."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from .features import OUT
from .event_models import read,GEOM,FLOW,TIERS
from .micro_labels import MICRO,HORIZONS
from .models import encode,forecasts,partition
from .evaluate import ledger,metrics
from .attribution import interval


def fit_predictions(f):
    result={}
    y={"pace":np.log1p(f.pace12_s)}
    for w in HORIZONS:
        side=f[f"t{w}_first05"]
        y[f"reach{w}"]=side.abs()
        y[f"sign{w}"]=(side>0).astype(float).where(side.notna()&(side!=0))
        y[f"swing{w}"]=np.log1p(f[f"t{w}_swing"])
        y[f"with{w}"]=f[f"t{w}_with"].clip(-25,25)
        y[f"against{w}"]=f[f"t{w}_against"].clip(-25,25)
    for tier,cols in (("geometry",GEOM),("book",GEOM+FLOW[:7]),("flow",GEOM+FLOW),
                      ("full",TIERS["full"])):
        x=encode(f,cols)
        for tag,target in y.items():
            p=forecasts(x,f,target.to_numpy())
            for i,fit in enumerate(("frozen","day","week")):
                result[f"{tier}_{tag}_{fit}"]=p[:,i]
        print("microfit",tier,flush=True)
    return pd.DataFrame(result),y


def run():
    f=read()
    m=pd.concat([pd.read_parquet(p) for p in sorted(MICRO.glob("*.parquet"))],ignore_index=True)
    assert set(m.uid)==set(f.uid)
    f=f.merge(m,on="uid",validate="one_to_one")
    p,targets=fit_predictions(f)
    split=f.date.map(partition)
    week=pd.to_datetime(f.date).dt.to_period("W")
    scores=[];ac=[];paired=[]
    for label in ("cal","test","sep"):
        use=split==label
        for tag,y in targets.items():
            mask=use&y.notna()
            for fit in ("frozen","day","week"):
                prior_loss=None
                for tier in ("geometry","book","flow","full"):
                    pred=p.loc[mask,f"{tier}_{tag}_{fit}"]
                    yy=y[mask]
                    if tag.startswith(("reach","sign")):
                        pred=pred.clip(0,1)
                        loss=(pred-yy)**2
                    else:
                        loss=(pred-yy).abs()
                    rho=spearmanr(pred,yy).statistic if yy.nunique()>1 else np.nan
                    scores.append(dict(split=label,tag=tag,fit=fit,tier=tier,obs=len(yy),score=loss.mean(),
                                       mean_obs=yy.mean(),mean_est=pred.mean(),rank=rho))
                    if prior_loss is None:
                        prior_loss=loss
                    else:
                        g=(prior_loss-loss).groupby(week[mask]).mean()
                        lo,hi,mn,mx=interval(g)
                        paired.append(dict(split=label,tag=tag,fit=fit,tier=tier,weeks=len(g),mean_gain=g.mean(),
                                           lo=lo,hi=hi,loo_min=mn,loo_max=mx))
        days=sorted(f.loc[use,"date"].unique())
        for w in HORIZONS:
            for fit in ("frozen","day","week"):
                for tier in ("geometry","book","flow","full"):
                    a=p.loc[use,f"{tier}_with{w}_{fit}"].to_numpy()
                    b=p.loc[use,f"{tier}_against{w}_{fit}"].to_numpy()
                    rank=np.maximum(a,b)
                    side=a>=b
                    g=f.loc[use,["date","decision_ns","uid"]].copy()
                    g["pay"]=np.where(side,f.loc[use,f"t{w}_with"],f.loc[use,f"t{w}_against"])
                    g["end"]=g.decision_ns+(w*1_000_000_000+100_000_000)
                    d,tr=ledger(g,rank,"pay","end",days)
                    ac.append(dict(split=label,h=int(w),fit=fit,tier=tier,**metrics(d,tr)))
    pd.DataFrame(scores).to_csv(OUT/"micro_scores.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"micro_paired.csv",index=False)
    pd.DataFrame(ac).to_csv(OUT/"micro_accounts.csv",index=False)
    p.insert(0,"uid",f.uid)
    p[split!="train"].to_parquet(OUT/"micro_predictions.parquet",index=False,compression="zstd")


if __name__=="__main__":
    with threadpool_limits(1):
        run()
