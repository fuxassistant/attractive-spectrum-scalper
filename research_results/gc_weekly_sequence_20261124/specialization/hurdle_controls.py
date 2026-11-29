"""Does the cash opportunity head add more than the quoted spread and mechanic?"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
import evaluate


def main():
    meta=pd.read_parquet(RUN/"data/meta.parquet")
    bank=np.load(RUN/"data/arrays.npz")
    meta["p_aux"]=bank["p_break"]
    meta["confirm"]=meta.family.str[-1].astype(int)
    for k in ["london","america","london_america"]:
        meta[k]=meta.session_bucket.eq(k).astype(int)
    m=np.maximum(bank["cash_follow"],bank["cash_invert"])
    meta["any"]=np.where(np.isfinite(m),m>0,np.nan)
    meta["one"]=np.where(np.isfinite(m),m>=1.,np.nan)
    gross=np.abs((bank["cash_follow"]-bank["cash_invert"])/2)
    meta["mid1"]=np.where(np.isfinite(gross),gross>=1.,np.nan)
    meta["mid4"]=np.where(np.isfinite(gross),gross>=4.,np.nan)
    base=["x_spread","scale","confirm","side","london","america","london_america"]
    folds=json.loads((RUN/"data/folds.json").read_text())
    frames=[]
    with threadpool_limits(1):
        for f in folds:
            fit=meta.iloc[:f["train_stop"]]
            held=meta.iloc[f["test_start_idx"]:f["test_stop"]].copy()
            for fields_name,fields in [("cost",base[:3]),("cost_clock_break",base+["p_aux"])]:
                for y in ["any","one"]:
                    previous=fit.dropna(subset=[y])
                    tree=HistGradientBoostingClassifier(max_iter=35,max_leaf_nodes=5,learning_rate=.08,
                        min_samples_leaf=60,l2_regularization=6,early_stopping=False,random_state=318)
                    tree.fit(previous[fields],previous[y].astype(int))
                    held[fields_name+"_"+y]=tree.predict_proba(held[fields])[:,1]
            frames.append(held)
    d=pd.concat(frames,ignore_index=True)
    ledger=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    d=ledger.merge(d[["origin_id","any","one","mid1","mid4","fold_id","cost_any","cost_one",
                   "cost_clock_break_any","cost_clock_break_one"]],on="origin_id",validate="one_to_one")
    for name in ["cash_hurdle","cash_hurdle_nobreak","cash_hurdle_one"]:
        pred=pd.read_parquet(HERE/"trained"/name/"predictions.parquet",columns=["origin_id","p_move","p_follow"])
        d=d.merge(pred.rename(columns={"p_move":name,"p_follow":"direction_"+name}),on="origin_id",validate="one_to_one")
    d["tight"]=-d.x_spread
    common=d[d.common].copy()
    metrics=[];results=[]
    for target in ["any","one","mid1","mid4"]:
        truth=common[common[target].notna()].copy()
        # Fixed structural levels in USD rather than looking at the test ranks.
        truth["spread_bin"]=pd.cut(truth.x_spread,[-1,.2,.4,.8,1.5,np.inf])
        for source in ["tight","cost_any","cost_one","cost_clock_break_any","cost_clock_break_one",
                        "cash_hurdle","cash_hurdle_nobreak","cash_hurdle_one"]:
            concord=0.;pairs=0
            for _,g in truth.groupby(["base","session_bucket","spread_bin"],observed=True):
                positives=g[target].sum();weight=positives*(len(g)-positives)
                if weight:
                    concord+=weight*roc_auc_score(g[target],g[source]);pairs+=weight
            metrics.append(dict(target=target,score=source,known=len(truth),prevalence=truth[target].mean(),
                auc=roc_auc_score(truth[target],truth[source]),auc_within_spread_session_base=concord/pairs))
    for model in ["cash_hurdle","cash_hurdle_one"]:
        d["side_score"]=d["direction_"+model]
        d["confidence"]=(d.side_score-.5).abs()
        d["combo"]=d[model]*d.confidence
        for score in [model,"confidence","combo","cost_one"]:
            for fraction in [.25,.50,.75]:
                piece=[]
                for j in range(1,44):
                    early=d[d.fold_id.between(max(0,j-4),j-1)]
                    g=d[(d.fold_id==j)&d.common].copy()
                    threshold=early.groupby("base")[score].quantile(1.-fraction)
                    allow=g[score].ge(g.base.map(threshold))
                    g["rule_action"]=np.where(allow,np.where(g.side_score>=.5,1,-1),0)
                    piece.append(g)
                out=pd.concat(piece,ignore_index=True)
                evaluate.summarize(out,out.rule_action.to_numpy(),model,"common",f"{score}_{fraction:.2f}",results)
    pd.DataFrame(metrics).to_csv(HERE/"hurdle_attribution.csv",index=False)
    pd.DataFrame(results).to_parquet(HERE/"hurdle_coverage.parquet",index=False)
    print("completed",len(metrics),"diagnostics and",len(results),"money slices")


if __name__=="__main__":main()
