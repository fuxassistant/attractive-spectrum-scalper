"""At the initial 4→2 event, distinguish a revisit from a revisit followed by a breakout."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .analogs import frozen_hidden
from .dataset import OUT
from .direct_week import source
from .train import geometry,Normalizer


def binary(y,pr,constant):
    if len(np.unique(y))!=2:
        return dict(n=len(y),rate=np.mean(y),auc=np.nan,brier=np.nan,constant_brier=np.nan)
    return dict(n=len(y),rate=y.mean(),forecast=pr.mean(),auc=roc_auc_score(y,pr),
                brier=np.mean((pr-y)**2),constant_brier=np.mean((constant-y)**2))


def run():
    f,_=source()
    prefixes=pd.read_parquet(OUT/"touch_prefixes.parquet").set_index("id").loc[f.id]
    race=pd.read_parquet(OUT/"touch_races.parquet").query("anchor=='edge'")
    tr=np.flatnonzero(f.split.eq("train"))
    raw={"geometry":geometry(f),"gru":frozen_hidden(f)}
    metrics=[];class_counts=[];preds=[]
    for radius,p in race.groupby("radius"):
        result=p.set_index("id").status.reindex(f.id).to_numpy()
        contact=prefixes.contact_state.to_numpy()
        # Class 0 = no revisit, 1 = continued after visit, 2 = recoiled, 3 = timeout after visit.
        y=np.select([contact==0,(contact==1)&(result==1),(contact==1)&(result==2),
                     (contact==1)&(result==0)],[0,1,2,3],default=-1)
        for split,g in f.groupby("split"):
            cl=y[g.index]
            class_counts.append(dict(radius=radius,split=split,n=len(g),unknown=(cl<0).sum(),
                                     no_return=(cl==0).sum(),then_continue=(cl==1).sum(),
                                     then_recoil=(cl==2).sum(),then_timeout=(cl==3).sum()))
        for feature,views in raw.items():
            x=Normalizer(views,tr).transform(views)
            fit=tr[y[tr]>=0];m=LogisticRegression(C=.12,max_iter=600).fit(x[fit],y[fit])
            probabilities=np.zeros((len(f),4))
            probabilities[:,m.classes_]=m.predict_proba(x)
            train_pr=np.bincount(y[fit],minlength=4)/len(fit)
            for split,g in f[f.split.ne("train")].groupby("split"):
                idx=g.index.to_numpy();ix=idx[y[idx]>=0];xdir=ix[np.isin(y[ix],[1,2])]
                visit_idx=idx[contact[idx]>=0]
                outputs=[("visit",visit_idx,contact[visit_idx]==1,1-probabilities[visit_idx,0],
                          contact[tr][contact[tr]>=0].mean()),
                         ("visit_then_continue",ix,y[ix]==1,probabilities[ix,1],train_pr[1]),
                         ("continue_given_both_resolved",xdir,y[xdir]==1,
                          probabilities[xdir,1]/probabilities[xdir,1:3].sum(1),train_pr[1]/train_pr[1:3].sum())]
                for head,_,truth,q,b in outputs:
                    metrics.append(dict(feature=feature,radius=radius,split=split,target=head,
                                        **binary(truth.astype(float),q,b)))
                rec=g[["id","day","signal"]].copy().assign(feature=feature,radius=radius,split=split)
                rec[["no_revisit","then_continue","then_recoil","then_timeout"]]=probabilities[idx]
                preds.append(rec)
    pd.DataFrame(metrics).to_csv(OUT/"touch_original_quality.csv",index=False)
    pd.DataFrame(class_counts).to_csv(OUT/"touch_joint_frequency.csv",index=False)
    pd.concat(preds,ignore_index=True).to_parquet(OUT/"touch_original_predictions.parquet",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):run()
