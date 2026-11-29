"""Post-primary, fixed depth-two interaction check for revisits and retest failures."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from .model import CAL_START, OUT, STUDIES, block_ci, geometry, observed, trends


def probabilities(x,y,train):
    labels = x.select_dtypes(include=["object","string"]).columns.tolist()
    design = ColumnTransformer([("category",OneHotEncoder(handle_unknown="ignore",sparse_output=False),labels)],
                               remainder="passthrough")
    model = make_pipeline(design,HistGradientBoostingClassifier(
        learning_rate=.06,max_iter=60,max_depth=2,min_samples_leaf=30,
        early_stopping=False,random_state=20261129))
    model.fit(x.loc[train],y.loc[train])
    return model.predict_proba(x)[:,1]


def run(out=OUT):
    all_events = pd.read_parquet(out/"enriched.parquet")
    reference = pd.read_parquet(out/"model_predictions_rolling.parquet")
    metrics, audit = [], []
    for task in ("revisit","loss"):
        s = STUDIES[task]
        for bank,g in all_events.groupby("bank"):
            y = observed(g,s)
            lines = pd.concat([trends(g,s,name) for name in ("sma20","vwap20")],axis=1)
            f = g[y.notna()&lines.notna().all(axis=1)]
            y,lines = y.loc[f.index],lines.loc[f.index]
            ref = reference[(reference.bank==bank)&(reference.task==task)].set_index("event_id")
            if set(ref.index)!=set(f.event_id):
                raise ValueError("population differs from linear benchmark")
            train = f.split.eq("train") & f.deadline_ns.lt(CAL_START)
            base = geometry(f,s)
            extra = pd.concat([base,lines],axis=1)
            pred = probabilities(base,y,train)
            enriched = probabilities(extra,y,train)
            poisoned = y.copy()
            poisoned.loc[~train] = 1 - poisoned.loc[~train]
            np.testing.assert_array_equal(probabilities(extra,poisoned,train),enriched)
            audit.append(dict(bank=bank,task=task,identical_support=len(ref),
                              later_labels_mutated=int((~train).sum())))
            for split in ("cal","test"):
                take = f.split.eq(split)
                actual = y[take]
                lb = (pred[take]-actual)**2
                le = (enriched[take]-actual)**2
                lo,hi = block_ci(f.day[take],lb-le)
                metrics.append(dict(task=task,bank=bank,split=split,n=len(lb),dates=f.day[take].nunique(),
                    brier_prior=((y[train].mean()-actual)**2).mean(),
                    brier_geometry=lb.mean(),brier_lines=le.mean(),brier_gain=(lb-le).mean(),low=lo,high=hi,
                    auc_geometry=roc_auc_score(actual,pred[take]),auc_lines=roc_auc_score(actual,enriched[take])))
    pd.DataFrame(metrics).to_csv(out/"model_nonlinear.csv",index=False)
    (out/"model_nonlinear_checks.json").write_text(json.dumps(audit,indent=2),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
