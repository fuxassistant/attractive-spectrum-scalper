"""Economic information in the same conditional branches when actual first class is revealed."""
from pathlib import Path
import json
import importlib.util
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent;RUN=HERE.parent;DATA=RUN/"data"
spec=importlib.util.spec_from_file_location("anchored_race",RUN/"race/train.py")
race=importlib.util.module_from_spec(spec);spec.loader.exec_module(race)
spec_eval=importlib.util.spec_from_file_location("anchored_cash",RUN/"race/verify.py")
econ=importlib.util.module_from_spec(spec_eval);spec_eval.loader.exec_module(econ)


def main():
    meta=pd.read_parquet(DATA/"meta.parquet")
    label=pd.read_parquet(HERE/"labels.parquet")
    source=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    known=source[source.common].sort_values(["signal_ns","origin_id"]).copy()
    matched=known.merge(label[["origin_id","fill_race","signal_postfill_race","signal_full_race"]],on="origin_id",validate="one_to_one")
    matched=matched[matched[["fill_race","signal_postfill_race","signal_full_race"]].ge(0).all(axis=1)].copy()
    z=np.load(DATA/"arrays.npz")
    d=meta[["origin_id","date","scale","family","session_bucket"]].copy()
    d["base"]=d.scale.astype(int).astype(str)+"/"+d.family;d["session"]=d.session_bucket
    d["cash_f"]=np.clip(z["cash_follow"]/d.scale,-6,6);d["cash_i"]=np.clip(z["cash_invert"]/d.scale,-6,6)
    folds=json.loads((DATA/"folds.json").read_text())
    rows=[];raw=[]
    for origin in ["fill","signal_postfill","signal_full"]:
        d["k"]=label[origin+"_race"].to_numpy()
        parts=[]
        for w in folds:
            s=d.iloc[w["test_start_idx"]:w["test_stop"]]
            s=s[s.origin_id.isin(matched.origin_id)]
            train=d.iloc[:w["train_stop"]];train=train[train.k.ge(0)]
            grid=s[["base","session"]].iloc[np.arange(len(s)).repeat(6)].reset_index(drop=True)
            grid["k"]=np.tile(np.arange(6),len(s))
            cf=race.conditional(train,grid,"cash_f");ci=race.conditional(train,grid,"cash_i")
            k=s.k.to_numpy();ii=np.arange(len(s));sc=s.scale.to_numpy()
            parts.append(pd.DataFrame(dict(origin_id=s.origin_id,k=k,oracle_f=cf[ii,k]*sc,oracle_i=ci[ii,k]*sc)))
        joined=matched.merge(pd.concat(parts),on="origin_id",validate="one_to_one")
        for how in ["cash_positive","cash_always"]:
            action=econ.act(joined.oracle_f.to_numpy(),joined.oracle_i.to_numpy(),how,joined)
            rows.append(dict(anchor=origin,rule=how,**econ.risk_control(joined,action)))
    pd.DataFrame(rows).to_csv(HERE/"teacher_oracles.csv",index=False)
    new=pd.read_parquet(HERE/"predictions.parquet");old=pd.read_parquet(RUN/"race/conditional.parquet")
    for origin in ["fill","signal_postfill","signal_full"]:
        for method in ["race","prior"]:
            if origin=="fill":
                m="tree" if method=="race" else "prior"
                p=old.set_index("origin_id").loc[matched.origin_id,[f"p_{m}_{k}" for k in range(6)]].to_numpy()
            else:
                chk=new[new.variant==origin+"_"+method].set_index("origin_id").loc[matched.origin_id]
                p=chk[[f"pclass_{k}" for k in range(6)]].to_numpy()
            y=matched[origin+"_race"].to_numpy()
            for scale,mask in [("all",np.ones(len(y),bool)),("2",matched.scale.eq(2)),("5",matched.scale.eq(5))]:
                yy=y[mask];pp=p[mask]; a=np.arange(len(yy))
                record=dict(anchor=origin,model=method,scale=scale,n=len(yy),logloss=np.mean(-np.log(np.maximum(pp[a,yy],1e-12))),
                    brier=np.mean(np.sum((pp-np.eye(6)[yy])**2,axis=1)))
                for k,name in [(0,"favourable"),(1,"adverse"),(2,"flip"),(4,"tie_adverse")]:
                    target=yy==k
                    record[name+"_count"]=target.sum()
                    record[name+"_auc"]=roc_auc_score(target,pp[:,k]) if np.unique(target).size==2 else np.nan
                raw.append(record)
    pd.DataFrame(raw).to_csv(HERE/"race_class_quality.csv",index=False)


if __name__=="__main__":main()
