"""Does predicting the conditional midpoint gain and cost separately improve an actual opening decision?"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from .profit_search import FOLDS
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

X=["spread","width","width_spread","inset_dist","iterations","center_crossings","low_visits","high_visits",
   "low_visit_age_s","high_visit_age_s","outside_fraction","low_edge_fraction","high_edge_fraction",
   "center_shift_frac","width_change_frac","low_shift_frac","high_shift_frac","path_efficiency","side","return_entry"]


def models(tr,work,leaf):
    x=tr[X].fillna(-999);xv=work[X].fillna(-999)
    obs=tr.status.ne(2);filled=tr.status.eq(1)
    train=tr[obs]; index=x.loc[obs]
    def tree():
        return ExtraTreesRegressor(n_estimators=100,max_depth=9,min_samples_leaf=leaf,max_features=.8,random_state=319,n_jobs=2)
    def weights(data):
        n=data.groupby("date").date.transform("size").to_numpy()
        return 1/n
    direct=tree().fit(index,train.net,sample_weight=weights(train))
    valid_entry=tr.entry_status.ne(2)
    pfill=ExtraTreesClassifier(n_estimators=100,max_depth=9,min_samples_leaf=leaf,max_features=.8,random_state=319,
            n_jobs=2).fit(x.loc[valid_entry],tr.entry_status[valid_entry].eq(1),sample_weight=weights(tr[valid_entry]))
    prob=pfill.predict_proba(xv)[:,1]
    trade=tr[filled]
    mid=tree().fit(x[filled],trade.mid_move,sample_weight=weights(trade)).predict(xv)
    toll=tree().fit(x[filled],trade.entry_toll+trade.exit_toll,sample_weight=weights(trade)).predict(xv)
    return dict(direct=direct.predict(xv),decomposed=prob*(mid-toll-.30),
                average_toll=prob*(mid-(trade.entry_toll+trade.exit_toll).mean()-.30),
                expected_if_free=prob*mid,prob=prob,mid=mid,toll=toll)


def eval_scores(sub,scores,margin):
    v=sub.copy()
    v["score"]=scores
    # All four alternatives share one causal origin. Sorted action order is the fixed tie-break.
    sel=v.loc[v.groupby("origin_id").score.idxmax()].copy()
    sel["take"]=sel.score>margin
    for k in ["net","mid_move","entry_toll","exit_toll","fee"]:
        sel[k]=sel[k].where(sel["take"],0)
    sel["filled"]=sel["take"]&sel.status.eq(1)
    sel["unknown"]=sel["take"]&sel.status.eq(2)
    return sel.groupby("date",as_index=False).agg(origins=("origin_id","size"),orders=("take","sum"),filled=("filled","sum"),
        unknown=("unknown","sum"),net=("net","sum"),mid_move=("mid_move","sum"),entry_toll=("entry_toll","sum"),
        exit_toll=("exit_toll","sum"),fee=("fee","sum"))


def run(study,out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    # Projection filter restricts both training and evaluation of this diagnostic to pre-March.
    f=pd.read_parquet(study/"attribution.parquet",filters=[("date","<","2026-03-01"),("policy_id","==",0)])
    f["return_entry"]=f.entry_mode.eq("return");f=f.sort_values(["origin_id","side","return_entry"]).reset_index(drop=True)
    frames=[];cal=[]
    for lo,hi in FOLDS:
        tr=f[f.date<lo];v=f[(f.date>=lo)&(f.date<hi)]
        for leaf in [20,60,120]:
            scores=models(tr,v,leaf)
            valid=v.status.eq(1).to_numpy();known=v.entry_status.ne(2).to_numpy()
            cal.append(dict(month=lo,leaf=leaf,n=len(v),known_entries=int(known.sum()),closed=int(valid.sum()),
                fill_brier=np.mean((scores["prob"][known]-v.entry_status.eq(1).to_numpy()[known])**2),
                mid_mae=np.mean(abs(scores["mid"][valid]-v.loc[valid,"mid_move"])),
                toll_mae=np.mean(abs(scores["toll"][valid]-(v.loc[valid,"entry_toll"]+v.loc[valid,"exit_toll"])))))
            for role in ["direct","decomposed","average_toll","expected_if_free"]:
                for margin in [0,.10,.25]:
                    frames.append(eval_scores(v,scores[role],margin).assign(month=lo,leaf=leaf,role=role,margin=margin))
        for ratio in [0,2,4,8,16]:
            chosen=np.where(v.nearest&v.return_entry&v.width_spread.ge(ratio),1.,-1.)
            frames.append(eval_scores(v,chosen,0.).assign(month=lo,leaf=0,role="fixed_width_spread",margin=ratio))
    d=pd.concat(frames,ignore_index=True);d.to_csv(out/"daily.csv",index=False)
    d.groupby(["role","leaf","margin"])[["origins","orders","filled","unknown","net","mid_move","entry_toll","exit_toll","fee"]].sum().to_csv(out/"summary.csv")
    pd.DataFrame(cal).to_csv(out/"prediction_quality.csv",index=False)
    write_json(out/"receipt.json",dict(input=sha256(study/"receipt.json"),source=sha256(Path(__file__)),folds=FOLDS,
        result=sha256(out/"summary.csv"),scope="Pre-March diagnostic; conditional costs and direction estimates, all monetary evaluation at charged spread and fee."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("study",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.study,a.out)
