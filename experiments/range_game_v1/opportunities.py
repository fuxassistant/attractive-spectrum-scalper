"""Retrospective opportunity and observed realization inside the precomputed activity gate."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .run import OUT,cohorts,state,admission


def run():
    m=joblib.load(OUT/"admission_all.joblib")
    calendar=cohorts(pd.Series([],dtype=str))
    sl=state.load_year(2026)
    pa,pe=admission._scores(sl,m)
    va,touch=admission._masks(sl)
    _,on=admission._gates(pa,va,touch,m["activity_floor"])
    labels=np.array([admission.labels(s) for s in sl])
    room=np.array([s["touch"]*((s["upper"]+s["lower"])/2-s["signal_close"]) for s in sl])
    dates=pd.to_datetime([s["episode_id"] for s in sl],unit="m",utc=True).strftime("%Y-%m-%d")
    rows=[]
    for name in ["primary","extended","q1","aug_10_14"]:
        ids=dates.isin(calendar[name])
        a,e=labels[ids,0,:],labels[ids,1,:]
        known=np.isfinite(a)
        strong=(pa[ids]>=m["activity_floor"])&known
        allowed=on[ids]>=0
        cash_known=allowed&np.isfinite(e)
        incomplete=(allowed&~np.isfinite(e)).any(axis=1)
        yi=np.where(cash_known,e,-np.inf).max(axis=1)
        positive=(yi>0)
        rows.append(dict(cohort=name,slots=sum(ids),label_rate=a[known].mean(),
                         high_score_rate=a[strong].mean(),scored_high=strong.sum(),structurally_allowed=allowed.sum(),
                         midpoint_room_gt_cost_fraction=(room[ids][allowed]>.5).mean(),
                         known_entry_labels=cash_known.sum(),entry_positive_fraction=(e[cash_known]>0).mean(),
                         positive_cash_auc=roc_auc_score(e[cash_known]>0,pe[ids][cash_known]),
                         slots_with_known_profitable_option=positive.sum(),slots_with_unresolved_option=incomplete.sum(),
                         oracle_cash_known_slots=np.maximum(0.,yi[~incomplete]).sum()))
    pd.DataFrame(rows).to_csv(OUT/"opportunities.csv",index=False)

if __name__=="__main__":
    run()

