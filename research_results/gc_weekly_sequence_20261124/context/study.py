"""Online hierarchical session/VWAP rules. Forecast every coming week before updating."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
import evaluate

TARGETS=["dir15","reach15","reverse15","edge","cost"]
CONFIGS={"mechanic":["base"],"vwap":["base","session_bucket","vwap_aligned","outer"],
         "vwap_break":["base","session_bucket","vwap_aligned","outer","risky"],
         "vwap_effort":["base","session_bucket","vwap_aligned","outer","effort_high"],
         "vwap_effort_break":["base","session_bucket","vwap_aligned","outer","effort_high","risky"]}


def numeric_state(source,cut):
    z=source.copy()
    for name,ref in [("risky","p_aux"),("effort_high","x_contracts_per_dollar")]:
        boundary=z.base.map(cut[ref])
        z[name]=np.select([z[ref].isna()|boundary.isna(),z[ref]>boundary],[-1,1],0)
    return z


def fit_week(previous,current,cols,week):
    cutoff=pd.Timestamp(week,tz="UTC").value
    weight=np.exp2(-(cutoff-previous.signal_ns)/(8*7*86400*10**9))
    train=previous[cols].copy()
    score=np.empty((len(current),len(TARGETS)))
    refs=[.5,.9,.9,0.,.5]
    table=[]
    for j,t in enumerate(TARGETS):
        observed=previous[t].notna()
        train[t+"_sum"]=previous[t].fillna(0)*weight
        train[t+"_n"]=observed*weight
        score[:,j]=(train[t+"_sum"].sum()+refs[j]*80)/(train[t+"_n"].sum()+80)
    for depth in range(1,len(cols)+1):
        keys=cols[:depth]
        totals=train.groupby(keys,as_index=False).sum(numeric_only=True)
        lookup=current[keys].merge(totals,on=keys,how="left",sort=False)
        for j,t in enumerate(TARGETS):
            val=lookup[t+"_sum"].fillna(0).to_numpy()
            n=lookup[t+"_n"].fillna(0).to_numpy()
            score[:,j]=(val+80*score[:,j])/(n+80)
        if depth==len(cols):
            table=current[keys].copy()
            table["past_effective_n"]=lookup.edge_n.fillna(0).to_numpy()
            table["conditional_p"]=score[:,0]
            table["edge_pred"]=score[:,3]
            table["cost_pred"]=score[:,4]
            table["week"]=week
            table["variant"]="_".join(cols)
    return score,table.drop_duplicates()


def main():
    data=RUN/"data"
    z=pd.read_parquet(data/"meta.parquet")
    a=np.load(data/"arrays.npz")
    np.testing.assert_array_equal(z.origin_id,a["origin_id"])
    names=json.loads((data/"schema.json").read_text())["static_names"]
    static=a["static"]
    for field in ["x_contracts_per_dollar","o_day_vwap_dist","x_position"]:
        z[field]=static[:,names.index(field)]
    z["base"]=z.scale.astype(str)+z.family
    z["vwap_aligned"]=np.select([z.o_day_vwap_dist.isna(),z.o_day_vwap_dist.ge(0)],[-1,1],0)
    z["outer"]=np.select([z.x_position.isna(),z.x_position.ge(.5)],[-1,1],0)
    z["p_aux"]=a["p_break"]
    z["dir15"]=a["y_dir"][:,1];z["reach15"]=a["y_reach"][:,1];z["reverse15"]=a["y_break"]
    z["edge"]=np.clip((a["cash_follow"]-a["cash_invert"])/2,-12,12)
    z["cost"]=np.clip(-(a["cash_follow"]+a["cash_invert"])/2,0,4)
    folds=json.loads((data/"folds.json").read_text())
    rows,groups=[],[]
    for f in folds:
        previous=z.iloc[:f["train_stop"]].copy()
        current=z.iloc[f["test_start_idx"]:f["test_stop"]].copy()
        cut=previous.groupby("base")[["p_aux","x_contracts_per_dollar"]].median()
        train=numeric_state(previous,cut)
        test=numeric_state(current,cut)
        for name,cols in CONFIGS.items():
            score,mapping=fit_week(train,test,cols,f["test_start"])
            groups.append(mapping.assign(variant=name))
            rows.append(pd.DataFrame(dict(origin_id=test.origin_id,fold_id=f["fold_id"],variant=name,
                p_follow=score[:,0],p_reach=score[:,1],p_break=score[:,2],ev_follow=score[:,3]-score[:,4],
                ev_invert=-score[:,3]-score[:,4],action=np.where(score[:,3]>=0,1,-1))))
    path=pd.concat(rows,ignore_index=True)
    path.to_parquet(HERE/"predictions.parquet",index=False)
    pd.concat(groups,ignore_index=True).to_parquet(HERE/"weekly_rules.parquet",index=False)
    ledger=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    economics=[];heads=[]
    for name,g in path.groupby("variant"):
        joined=evaluate.check_prediction(g,ledger,name,False)
        evaluate.evaluate(joined,name,economics,heads,by_family=False)
    pd.DataFrame(economics).to_parquet(HERE/"economics.parquet",index=False)
    pd.DataFrame(heads).to_parquet(HERE/"teachers.parquet",index=False)
    print(len(folds),len(path),len(economics),flush=True)


if __name__=="__main__":main()
