"""Matched capacity/seed LSTM ablation of information observed after last closed minute."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"path"))
sys.path.insert(0,str(RUN/"evaluation"))
import online
import evaluate

GROUPS={"gap_none":[],"gap_flow":[*range(8),16],"gap_flow_spread":[*range(11),16],
        "gap_book":[0,*range(8,17)],"gap_full":list(range(17)),"gap_full_nobreak":list(range(17))}


def summarize():
    meta=pd.read_parquet(RUN/"data/meta.parquet",columns=["origin_id","physical_age_s"])
    ledger=pd.read_parquet(RUN/"evaluation/ledger.parquet").merge(meta,on="origin_id",validate="one_to_one")
    refs=pd.read_parquet(HERE/"trained/gap_none/predictions.parquet",
                         columns=["origin_id","p_follow"]).rename(columns={"p_follow":"ref_probability"})
    ledger=ledger.merge(refs,on="origin_id",validate="one_to_one")
    records=[];economics=[];heads=[]
    for name in GROUPS:
        pred=pd.read_parquet(HERE/"trained"/name/"predictions.parquet").rename(columns={
            "p_move":"p_reach","score_follow":"ev_follow","score_invert":"ev_invert"})
        z=evaluate.check_prediction(pred,ledger,name,False)
        evaluate.evaluate(z,name,economics,heads,by_family=False)
        common=z[z.common]
        byage=pd.cut(common.physical_age_s,[-1,10,30,np.inf],right=False).cat.add_categories(["missing"]).fillna("missing")
        for interval,g in [("all",common),*common.groupby(byage,observed=True)]:
            valid=g[g.y_follow.notna()]
            if valid.empty:continue
            loss=lambda p:np.where(valid.y_follow>0,-np.log(np.clip(p,1e-6,1)),
                                  -np.log(np.clip(1-p,1e-6,1)))
            diff=pd.Series(loss(valid.ref_probability)-loss(valid.p_follow),index=valid.index)
            score_delta=diff.groupby(valid.week).mean()
            size=len(score_delta)
            lo,hi=evaluate.ci(score_delta) if size>=4 else (np.nan,np.nan)
            a=g[g.follow.notna()]
            cash=np.where(a.p_follow>=.5,a.follow,a.opp)
            ref_cash=np.where(a.ref_probability>=.5,a.follow,a.opp)
            records.append(dict(variant=name,age=str(interval),slots=len(g),known_dir=len(valid),
                auc=roc_auc_score(valid.y_follow,valid.p_follow) if valid.y_follow.nunique()==2 else np.nan,
                pooled_ll=loss(valid.p_follow).mean(),paired_weekly_ll_gain=score_delta.mean(),lo=lo/size,hi=hi/size,
                known_cash=len(a),forced_cash=cash.sum(),cash_diff=(cash-ref_cash).sum()))
    pd.DataFrame(records).to_csv(HERE/"by_age.csv",index=False)
    pd.DataFrame(economics).to_parquet(HERE/"economics.parquet",index=False)
    pd.DataFrame(heads).to_parquet(HERE/"metrics.parquet",index=False)


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    t,ids,folds=online.get_data()
    raw=np.load(HERE/"gap.npz")
    np.testing.assert_array_equal(ids,raw["origin_id"])
    normalized=online.normalize(raw["seq"],folds[0]["train_stop"],1)
    static=t["c"]
    width=raw["seq"].shape[-1]
    for name,cols in GROUPS.items():
        c=np.zeros_like(normalized)
        visible=cols+[i+width for i in cols]
        c[:,:,visible]=normalized[:,:,visible]
        t["c"]=torch.cat([static,torch.from_numpy(c.reshape(len(ids),-1))],axis=1).contiguous()
        online.VARIANTS[name]=dict(bricks=True,penalty=1.5,no_break=name.endswith("nobreak"))
        online.run(name,t,ids,folds,folder=HERE/"trained")
    summarize()


if __name__=="__main__":main()
