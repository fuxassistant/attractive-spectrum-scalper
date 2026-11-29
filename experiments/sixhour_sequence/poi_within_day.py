"""Check if risk rankings distinguish candidate signals inside the same day."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .dataset import OUT
from .poi_quote_risk_fit import FLOOR


def score(g,field):
    wins=0.
    pairs=0
    ds=[]
    for _,day in g.groupby(field):
        y=day.actual.to_numpy()
        p=day.p.to_numpy()
        yes=p[y==1]
        no=p[y==0]
        if not len(yes) or not len(no):continue
        diff=yes[:,None]-no[None,:]
        count=np.sum(diff>0)+.5*np.sum(diff==0)
        wins+=count;pairs+=diff.size
        ds.append(count/diff.size)
    return dict(comparable_groups=len(ds),pairs=pairs,within_weighted=wins/pairs if pairs else np.nan,
                typical_group=float(np.median(ds)) if ds else np.nan)


def run():
    forecast=pd.read_parquet(OUT/"poi_quote_risk_predictions.parquet")
    use=forecast[(forecast.day>=FLOOR) & forecast.cadence.eq("frozen")]
    use=use.dropna(subset=["actual","p"]).copy()
    use["week"]=pd.to_datetime(use.day).dt.to_period("W-SUN")
    rows=[]
    for (stage,target,model),g in use.groupby(["stage","target","model"]):
        for split,z in [("all",g),*list(g.groupby("split"))]:
            overall=roc_auc_score(z.actual,z.p) if z.actual.nunique()>1 else np.nan
            for clock in ["day","week"]:
                rows.append(dict(stage=stage,target=target,model=model,split=split,group=clock,
                                 evaluated=len(z),overall_auc=overall,**score(z,clock)))
    pd.DataFrame(rows).to_csv(OUT/"poi_quote_risk_within.csv",index=False)


if __name__=="__main__":run()
