"""Same online LSTM on alternative material size and ex-ante feasible-cost candidates."""
from pathlib import Path
import sys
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


def summarize():
    z=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    labels=pd.read_parquet(HERE/"scaled.parquet")
    metrics=[];cash=[]
    for name in ["dual_area15","two_bodies","cheap_train","matched_training_count","cash_hurdle","cash_hurdle_nobreak","cash_hurdle_one"]:
        directory=RUN/"path" if name=="dual_area15" else HERE
        p=pd.read_parquet(directory/"trained"/name/"predictions.parquet")
        g=z.merge(p,on="origin_id",validate="one_to_one").merge(labels,on="origin_id",validate="one_to_one")
        for suffix,threshold in [("zero",0.),("one",1.)]:
            maximum=np.maximum(g.follow,g.opp)
            sufficient=maximum.gt(0.) if threshold==0 else maximum.ge(threshold)
            g["money_"+suffix]=sufficient.astype(float).where(maximum.notna())
            g["cashside_"+suffix]=g.follow.gt(g.opp).astype(float).where(sufficient)
        common=g[g.common]
        for group,h in [("all",common),("cheap",common[common.x_spread.le(.25*common.scale)]),
                        ("Re500",common[common.scale.eq(5)]),("all_Re500_streams",g[g.scale.eq(5)])]:
            for target in ["y_follow","dir15","money_zero","cashside_zero","money_one","cashside_one"]:
                k=h[h[target].notna()]
                prob=(k.p_move if target.startswith("money") else k.p_follow).clip(1e-6,1-1e-6)
                ll=np.where(k[target]>0,-np.log(prob),-np.log1p(-prob))
                metrics.append(dict(variant=name,cohort=group,target=target,known=len(k),auc=roc_auc_score(k[target],prob),
                    ll=ll.mean(),equal_week_ll=pd.Series(ll,index=k.index).groupby(k.week).mean().mean()))
            if group=="all_Re500_streams":continue
            h=h.sort_values("signal_ns")
            side=np.where(h.p_follow>=.5,1,-1)
            action=np.where(h.score_follow>=h.score_invert,1,-1)
            active=np.maximum(h.score_follow,h.score_invert)>0
            for rule,a in [("side50",side),("cash_side",action),("cash_gate",np.where(active,action,0)),
                           ("hurdle_gate",np.where(h.p_move.ge(.5),side,0))]:
                evaluate.summarize(h,a,name,group,rule,cash)
    pd.DataFrame(metrics).to_csv(HERE/"comparison.csv",index=False)
    pd.DataFrame(cash).to_parquet(HERE/"economics.parquet",index=False)


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    t,ids,folds=online.get_data()
    m=pd.read_parquet(RUN/"data/meta.parquet")
    cheap=m.x_spread.le(m.scale/4).to_numpy()
    rng=np.random.default_rng(14913)
    random=np.zeros(len(m),bool)
    for _,indices in m.groupby(["date","scale","family","session_bucket","side"]).indices.items():
        indices=np.asarray(indices)
        n=int(cheap[indices].sum())
        random[rng.choice(indices,n,replace=False)]=True
    np.testing.assert_equal(cheap.sum(),random.sum())
    for f in folds:assert cheap[:f["train_stop"]].sum()==random[:f["train_stop"]].sum()
    scaled=pd.read_parquet(HERE/"scaled.parquet").set_index("origin_id").loc[ids]
    for variant in ["two_bodies","cheap_train","matched_training_count","cash_hurdle","cash_hurdle_nobreak","cash_hurdle_one"]:
        config=dict(bricks=True,penalty=1.5)
        tensors=t.copy()
        if variant=="two_bodies":
            tensors["dir"]=torch.tensor(scaled.dir15.to_numpy(np.float32)[:,None])
            tensors["activity"]=t["activity"].clone()
            tensors["activity"][:,0]=torch.tensor(scaled.reach15.to_numpy(np.float32))
        elif variant.startswith("cash_hurdle"):
            performance=t["val"]
            best=performance.max(dim=1).values
            enough=best.ge(1.) if variant.endswith("one") else best.gt(0)
            applicable=best.isfinite()
            tensors["dir"]=(performance[:,0]>performance[:,1]).float().where(enough,torch.nan)[:,None]
            tensors["activity"]=t["activity"].clone()
            tensors["activity"][:,0]=enough.float().where(applicable,torch.nan)
            config["no_break"]=variant.endswith("nobreak")
        else:
            config["use_training_mask"]=True
            tensors["training_mask"]=torch.from_numpy(cheap if variant=="cheap_train" else random)
        online.VARIANTS[variant]=config
        saved=HERE/"trained"/variant
        if (saved/"predictions.parquet").exists() and (saved/"fold43.pt").exists():
            checkpoint=torch.load(saved/"fold43.pt",weights_only=True,map_location="cpu")
            matched=pd.read_parquet(saved/"predictions.parquet",columns=["origin_id","fold_id"])
            np.testing.assert_array_equal(matched.origin_id,ids[folds[0]["train_stop"]:])
            assert checkpoint["config"]==config and matched.fold_id.nunique()==44
            continue
        online.run(variant,tensors,ids,folds,folder=HERE/"trained")
    summarize()


if __name__=="__main__":main()
