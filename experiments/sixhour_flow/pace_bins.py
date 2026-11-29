"""Illustrate strictly past forecast bands in seconds, dollars per ounce and event frequency."""
import pandas as pd
import numpy as np
from .features import OUT
from .micro_labels import MICRO
from .models import partition


def run():
    p=pd.read_parquet(OUT/"micro_predictions.parquet",columns=["uid","full_pace_day","full_swing30_day","full_reach5_day"])
    rows=[]
    for path in MICRO.glob("*.parquet"):
        m=pd.read_parquet(path,columns=["uid","pace12_s","t30_swing","t5_first05"])
        rows.append(m.assign(date=path.stem))
    f=p.merge(pd.concat(rows),on="uid",validate="one_to_one")
    f["split"]=f.date.map(partition)
    f["shift5"]=f.t5_first05.abs()
    result=[]
    for feature,label,transform in (("full_pace_day","pace12_s",np.expm1),("full_swing30_day","t30_swing",np.expm1),
                                    ("full_reach5_day","shift5",lambda x:np.clip(x,0,1))):
        q=np.quantile(f.loc[f.split=="cal",feature],[.25,.50,.75])
        f["quartile"]=np.searchsorted(q,f[feature],side="right")+1
        for (split,k),g in f.groupby(["split","quartile"]):
            y=g[label].dropna()
            result.append(dict(feature=label,split=split,quartile=k,known=len(y),mean=y.mean(),q25=y.quantile(.25),
                               median=y.median(),q75=y.quantile(.75),forecast_median=np.median(transform(g[feature]))))
    pd.DataFrame(result).to_csv(OUT/"pace_bands.csv",index=False)


if __name__=="__main__":
    run()
