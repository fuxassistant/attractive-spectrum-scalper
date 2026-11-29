"""Measure whether prior paths through today's as-of anchor prices forecast another rotation."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from . import context
from .engine import OUT,SECOND

def describe(day,i,w):
    low,high=day["B"][i],day["C"][i]
    start=i+1-w
    if (start<0 or day["t_ns"][i]-day["t_ns"][start]!=(w-1)*SECOND or
            day["epoch"][i]!=day["epoch"][start] or not day["quote_valid"][start:i+1].all()):
        return [0.]*7
    x=(day["mid"][start:i+1]-low)/(high-low)
    side=np.where(x<=.2,-1,np.where(x>=.8,1,0))
    z=side[side!=0]
    def age(s):
        v=np.flatnonzero(side==s)
        return (len(side)-v[-1]-1)/w if len(v) else 1.
    return [1.,np.count_nonzero(np.diff(z)),np.count_nonzero(np.diff(x>=.5)),
            np.mean((x>=-.2)&(x<=1.2)),age(-1),age(1),(x[-1]-x[0])/max(.01,np.abs(np.diff(x)).sum())]


def run():
    a=pd.read_parquet(OUT/"anchors.parquet").query("eligible").copy()
    cols=[f"prior_{w}_{n}" for w in (180,540) for n in ("ok","turn","cross","in","lower_age","upper_age","drift")]
    for d in context.DATES:
        day=context.load_day(d)
        mask=a.date.eq(d)
        a.loc[mask,cols]=[sum([describe(day,i,w) for w in (180,540)],[]) for i in a.loc[mask,"row_idx"]]
    a.to_parquet(OUT/"anchored_history.parquet",index=False)
    groups={"geometry":context.GROUPS["geometry"],"geometry+prior":context.GROUPS["geometry"]+cols,
            "rich":context.FEATURES,"rich+prior":context.FEATURES+cols}
    rows=[]
    for label,features in groups.items():
        dev=a[a.date<"2026-08-26"].dropna(subset=["activity"])
        test=a[a.date>="2026-08-27"].dropna(subset=["activity"])
        fit=ExtraTreesClassifier(n_estimators=16,max_depth=5,min_samples_leaf=10,random_state=2026).fit(dev[features],dev.activity)
        p=fit.predict_proba(test[features])[:,1]
        a.loc[test.index,"score_"+label]=p
        rows.append(dict(model=label,train=len(dev),train_rotations=dev.activity.sum(),test=len(test),rotations=test.activity.sum(),
                         auc=roc_auc_score(test.activity,p),ap=average_precision_score(test.activity,p)))
    pd.DataFrame(rows).to_csv(OUT/"anchored_history_auc.csv",index=False)
    # Direct 2x2 diagnostic, restricted to complete past & known future, and a comparison with unknown future counts.
    t=a[a.date.ge("2026-08-27")&a.prior_180_ok.eq(1)].copy()
    t["past_roundtrip"]=t.prior_180_turn.ge(2)
    t.groupby("past_roundtrip").activity.agg(["size","count","sum","mean"]).to_csv(OUT/"past_rotation_table.csv")

if __name__=="__main__":
    run()
