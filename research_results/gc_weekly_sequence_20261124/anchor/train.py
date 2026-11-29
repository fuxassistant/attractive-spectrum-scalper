"""Matched fit-anchored versus decision-price-anchored direction and race training."""
from pathlib import Path
import json
import importlib.util
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent; RUN=HERE.parent;DATA=RUN/"data"
spec=importlib.util.spec_from_file_location("weekly_race_models",RUN/"race/train.py")
race=importlib.util.module_from_spec(spec);spec.loader.exec_module(race)


def main():
    (HERE/"weekly").mkdir(exist_ok=True)
    z=np.load(DATA/"arrays.npz"); names=json.loads((DATA/"schema.json").read_text())["static_names"]
    features=pd.read_parquet(DATA/"meta.parquet",columns=["origin_id","date","scale","side","family","session_bucket","signal_ns"])
    x=pd.concat([features,pd.DataFrame(z["static"],columns=names)],axis=1)
    x["base"]=x.scale.astype(int).astype(str)+"/"+x.family
    x["session"]=x.session_bucket;x["external"]=z["p_break"]
    x["cash_f"]=np.clip(z["cash_follow"]/x.scale,-6,6);x["cash_i"]=np.clip(z["cash_invert"]/x.scale,-6,6)
    labels=pd.read_parquet(HERE/"labels.parquet");np.testing.assert_array_equal(labels.origin_id,x.origin_id)
    p0=pd.read_parquet(RUN/"race/predictions.parquet")
    fixed_cash=p0[p0.variant.eq("race_direct")].set_index("origin_id")
    columns=[*names,"external"];folds=json.loads((DATA/"folds.json").read_text())
    with threadpool_limits(1):
        for w in folds:
            dest=HERE/"weekly"/(w["test_start"]+".parquet")
            if dest.exists():continue
            stack=[];a=w["test_start_idx"];b=w["test_stop"]
            for mode in ["signal_postfill","signal_full"]:
                d=x.assign(k=labels[mode+"_race"],direction=labels[mode+"_direction"],reach=labels[mode+"_reach"])
                train=d.iloc[:w["train_stop"]]; test=d.iloc[a:b]; mature=train[train.k.ge(0)]
                known=labels[mode+"_race_ns"].iloc[:w["train_stop"]]
                assert known.max()<test.signal_ns.min()
                grid=test[["base","session"]].iloc[np.arange(len(test)).repeat(6)].reset_index(drop=True)
                grid["k"]=np.tile(np.arange(6),len(test))
                cf=race.conditional(mature,grid,"cash_f");ci=race.conditional(mature,grid,"cash_i")
                reach=race.conditional(mature,grid,"reach");direction=race.conditional(mature,grid,"direction")
                reach[:,[0,1,3,4]]=1.;reach[:,5]=0.;direction[:,[0,3]]=1.;direction[:,[1,4]]=0.
                first=race.classifier(mature,columns,"k")
                P=race.race_prob(first,test[columns])
                prior=race.prior_probs(mature,grid)
                direct=race.classifier(train,columns,"direction")
                direct_reach=race.classifier(train,columns,"reach")
                source=fixed_cash.loc[test.origin_id]
                common=dict(origin_id=test.origin_id.to_numpy(),fold=w["test_start"],fold_id=w["fold_id"],
                            p_break=test.external.to_numpy(),p_break_external=test.external.to_numpy())
                stack.append(pd.DataFrame(dict(**common,variant=mode+"_direct",p_follow=direct.predict_proba(test[columns])[:,1],
                    p_reach=direct_reach.predict_proba(test[columns])[:,1],ev_follow=source.ev_follow.to_numpy(),ev_invert=source.ev_invert.to_numpy())))
                for teacher,prob in [("race",P),("prior",prior)]:
                    val=race.predict_values(prob,reach,direction,cf,ci,test.scale.to_numpy())
                    record=pd.DataFrame(dict(**common,variant=mode+"_"+teacher,**val))
                    for k in range(6):record[f"pclass_{k}"]=prob[:,k]
                    stack.append(record)
                if w["fold_id"] in [0,43]:
                    first.save_model(str(HERE/(w["test_start"]+"_"+mode+"_race.cbm")))
                    direct.save_model(str(HERE/(w["test_start"]+"_"+mode+"_direct.cbm")))
            pd.concat(stack,ignore_index=True).to_parquet(dest,index=False)
            if (w["fold_id"]+1)%4==0:print("anchor",w["fold_id"]+1,"/44",flush=True)
    outputs=pd.concat([pd.read_parquet(HERE/"weekly"/(w["test_start"]+".parquet")) for w in folds],ignore_index=True)
    assert outputs.groupby("variant").origin_id.nunique().eq(44200).all()
    outputs.to_parquet(HERE/"predictions.parquet",index=False)


if __name__=="__main__":main()
