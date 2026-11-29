"""Past-only base-rate comparison, with conditional versus absolute direction separated."""
import json

import numpy as np
import pandas as pd

from collect import auc
from train import DATA, HERE, binary_loss


def main():
    preds=pd.read_parquet(HERE/"predictions.parquet")
    points=pd.read_parquet(DATA/"meta.parquet",columns=["origin_id","date","family","scale","side","session_bucket"])
    with np.load(DATA/"arrays.npz") as x:
        points["y_side"]=x["y_dir"][:,1]
        points["y_reach"]=x["y_reach"][:,1]
        points["y_break"]=x["y_break"]
        margin=x["cash_follow"]-x["cash_invert"]
        points["y_cash"]=np.where(abs(margin)>1e-6,margin>0,np.nan)
    folds=json.loads((DATA/"folds.json").read_text())
    prior=[]
    strats=["scale","family","session_bucket","side"]
    for f in folds:
        p=points.iloc[f["test_start_idx"]:f["test_stop"]].copy()
        h=points.iloc[:f["train_stop"]]
        ix=pd.MultiIndex.from_frame(p[strats])
        for target in ["y_side","y_reach","y_break","y_cash"]:
            groups=h.groupby(strats)[target].agg(["sum","count"])
            total=h[target].mean()
            rates=(groups["sum"]+30*total)/(groups["count"]+30)
            p["p_prior_"+target]=rates.reindex(ix).fillna(total).to_numpy()
        prior.append(p)
    predictions=preds.merge(pd.concat(prior),on="origin_id",validate="many_to_one")
    tag={"y_side":"p_follow","y_reach":"p_reach","y_break":"p_break","y_cash":"p_trade"}
    predictions["p_trade"]=predictions.get("p_trade",predictions.p_follow).fillna(predictions.p_follow)
    rows=[]
    for variant,d in predictions.groupby("variant"):
        for target,name in tag.items():
            y=d[target].to_numpy()
            yhat=d[name].to_numpy()
            pre=d["p_prior_"+target].to_numpy()
            ll=binary_loss(y,yhat); pll=binary_loss(y,pre)
            rows.append(dict(variant=variant,target=target,known=np.isfinite(y).sum(),model_ll=ll,prior_ll=pll,ll_gain=pll-ll,
                         model_auc=auc(y,yhat),prior_auc=auc(y,pre),mean_prediction=yhat.mean(),rate=np.nanmean(y)))
    pd.DataFrame(rows).to_csv(HERE/"past_base_rates.csv",index=False)


if __name__=="__main__":main()
