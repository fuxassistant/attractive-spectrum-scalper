"""Paired week-level estimates and uncertainty for the frozen tabular controls."""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss,roc_auc_score
from threadpoolctl import threadpool_limits


HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
sys.path.insert(0,str(DATA))
from build import build_frame


def summarize(rows):
    grouped=rows.groupby(["variant","account","rule"])
    money=grouped[["net","n_in","gross_win","loss","total_cash_rows"]].sum().reset_index()
    return money


def week_signals(base,y):
    frame=base.copy()
    i=frame.index.to_numpy()
    flag=np.isfinite(y[i])
    frame=frame.iloc[np.flatnonzero(flag)]
    yy=y[i][flag]
    return (roc_auc_score(yy,frame.p_follow) if np.unique(yy).size==2 else np.nan,
            log_loss(yy,frame.p_follow,labels=[0,1]))


def bootstrap(v,fun="mean"):
    x=np.asarray(v); rng=np.random.default_rng(81931)
    w=4;n=len(x)
    indices=(rng.integers(n,size=(5000,(n+w-1)//w))[:,:,None]+np.arange(w))%n
    sampled=x[indices.reshape(len(indices),-1)[:,:n]]
    stat=sampled.mean(axis=1) if fun=="mean" else sampled.sum(axis=1)
    return list(np.quantile(stat,[.025,.975]).astype(float))


def inspect_models(predictions,p,folds):
    rows,_=build_frame()
    details=[]
    for inputs in ["static","blocks"]:
        for w in [folds[0],folds[-1]]:
            bundle=joblib.load(HERE/"weekly"/inputs/(w["test_start"]+".joblib"))
            start,stop=w["test_start_idx"],w["test_stop"]
            test=rows.iloc[start:stop]
            x=test[bundle["xcols"]].to_numpy(np.float32)
            xp=np.column_stack([x,p[start:stop]])
            actual=bundle["direction_p"].predict_proba(xp)[:,1]
            old=predictions[(predictions.variant==inputs+"_break")&(predictions.fold==w["test_start"])]
            np.testing.assert_array_equal(old.origin_id,test.origin_id)
            np.testing.assert_array_equal(old.p_follow,actual)
            train=rows.iloc[:w["train_stop"]].assign(p=p[:w["train_stop"]])
            med=train.groupby(["scale","family"]).p.median()
            neutral=med.reindex(pd.MultiIndex.from_frame(test[["scale","family"]])).to_numpy()
            xp[:,-1]=neutral
            substituted=bundle["direction_p"].predict_proba(xp)[:,1]
            nodes=np.concatenate([stage[0].nodes for stage in bundle["direction_p"]._predictors])
            splits=nodes[nodes["is_leaf"]==0]
            p_splits=splits[splits["feature_idx"]==x.shape[1]]
            details.append(dict(input=inputs,week=w["test_start"],n=len(test),
                tree_splits=len(splits),p_splits=len(p_splits),p_root=(p_splits["depth"]==0).sum(),
                max_probability_change=np.max(np.abs(actual-substituted)),
                mean_absolute_probability_change=np.mean(np.abs(actual-substituted)),
                changed_sign=(np.greater_equal(actual,.5)!=np.greater_equal(substituted,.5)).sum()))
    pd.DataFrame(details).to_csv(HERE/"p_input_intervention.csv",index=False)


def main():
    meta=pd.read_parquet(DATA/"meta.parquet")
    z=np.load(DATA/"arrays.npz"); direction=z["y_dir"][:,1]
    predictions=pd.read_parquet(HERE/"predictions.parquet")
    receipt={}
    results=[]; grid=[]
    index=pd.Series(np.arange(len(meta)),index=meta.origin_id)
    ledger=pd.read_parquet(HERE.parent/"evaluation/ledger.parquet",columns=["origin_id","common"])
    by_id=ledger.set_index("origin_id").common
    for variant,sub in predictions.groupby("variant"):
        ix=index.loc[sub.origin_id].to_numpy()
        assert np.array_equal(z["p_break"][ix],sub.p_break_external.to_numpy().astype(np.float32))
        assert np.isfinite(sub[["p_follow","p_reach","p_break","ev_follow","ev_invert"]]).all().all()
        frame=sub.assign(i=ix).set_index("i")
        common=by_id.loc[frame.origin_id].to_numpy()
        for account,keep in [("all_fixed",np.ones(len(frame),bool)),("common",common)]:
            a=frame.iloc[np.flatnonzero(keep)]
            for fold,g in a.groupby("fold"):
                indexes=g.index.to_numpy()
                f=z["cash_follow"][indexes]; inv=z["cash_invert"][indexes]
                known=np.isfinite(f)&np.isfinite(inv)
                auc,ce=week_signals(g,direction)
                for rule in ["sign50","confidence55","cash_heads"]:
                    if rule=="sign50": s=np.where(g.p_follow>=.5,1,-1)
                    if rule=="confidence55": s=np.select([g.p_follow>=.55,g.p_follow<=.45],[1,-1],default=0)
                    if rule=="cash_heads": s=np.where(np.maximum(g.ev_follow,g.ev_invert)>0,np.where(g.ev_follow>=g.ev_invert,1,-1),0)
                    cash=np.select([s==1,s==-1],[f,inv],default=0.)
                    net=cash[known]
                    results.append(dict(variant=variant,account=account,fold=fold,rule=rule,auc=auc,ce=ce,
                        net=net.sum(dtype=np.float64),n_in=(s!=0).sum(),gross_win=net[net>0].sum(dtype=np.float64),
                        loss=-net[net<0].sum(dtype=np.float64),total_cash_rows=known.sum()))
    rows=pd.DataFrame(results)
    rows.to_csv(HERE/"weekly_comparison.csv",index=False)
    summarize(rows).to_csv(HERE/"economic_summary.csv",index=False)
    for account in ["all_fixed","common"]:
        for rule in ["sign50","confidence55","cash_heads"]:
            m=rows[(rows.account==account)&(rows.rule==rule)]
            for old,new in [("static","static_break"),("blocks","blocks_break"),("static","blocks"),("static_break","blocks_break")]:
                a=m[m.variant.eq(old)].set_index("fold"); b=m[m.variant.eq(new)].set_index("fold")
                assert a.index.equals(b.index)
                for col,agg in [("auc","mean"),("ce","mean"),("net","sum")]:
                    delta=(b[col]-a[col]).dropna()
                    lo,hi=bootstrap(delta,agg)
                    grid.append(dict(account=account,rule=rule,base=old,other=new,metric=col,
                        estimate=delta.mean() if agg=="mean" else delta.sum(),lo=lo,hi=hi,winning_weeks=(delta.gt(0) if col!="ce" else delta.lt(0)).sum(),weeks=len(delta)))
    pd.DataFrame(grid).to_csv(HERE/"paired_comparison.csv",index=False)
    receipt.update(rows=len(predictions),variants=sorted(predictions.variant.unique()),
                   fold_counts=predictions.groupby("variant").fold.nunique().to_dict(),
                   oof_break_input_exact=True,shape=list(predictions.shape))
    with threadpool_limits(2):
        inspect_models(predictions,z["p_break"],json.loads((DATA/"folds.json").read_text()))
    (HERE/"verification.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")


if __name__=="__main__": main()
