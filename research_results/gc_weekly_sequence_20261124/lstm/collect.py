"""Assemble strictly prequential checkpoint/recipe choices and score weekly forecasts."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from train import DATA, EPOCHS, HERE, OUT, binary_loss
from network import RECIPES


def auc(y,p):
    keep=np.isfinite(y)&np.isfinite(p)
    return float(roc_auc_score(y[keep],p[keep])) if np.unique(y[keep]).size==2 else np.nan


def scores(d):
    a = d["action"].to_numpy()
    native = np.where(a>0,d.cash_follow,np.where(a<0,d.cash_invert,0.))
    tradable = np.isfinite(d.cash_follow)&np.isfinite(d.cash_invert)
    fair = tradable & (a!=0)
    abs_diff = np.abs(d.p_follow-.5)
    truth=d.y_dir.to_numpy()
    correct=(d.p_follow.to_numpy()>=.5)==(truth>=.5)
    th=np.isfinite(truth)
    high=th&(abs_diff>=.05)
    up=np.where(d.side.eq(1),truth,1-truth)
    p_up=np.where(d.side.eq(1),d.p_follow,1-d.p_follow)
    return dict(n=len(d),known_dir=th.sum(),active=int((a!=0).sum()),known_trade=fair.sum(),
                mean_confidence=float(abs_diff.mean()),strong=int(high.sum()),
                accuracy=correct[th].mean() if th.any() else np.nan,
                strong_accuracy=correct[high].mean() if high.any() else np.nan,
                dir15_ll=binary_loss(truth,d.p_follow.to_numpy()),
                dir15_auc=auc(truth,d.p_follow.to_numpy()),absolute_up_auc=auc(up,p_up),
                break_auc=auc(d.y_break,d.p_break),
                reach_auc=auc(d.y_reach,d.p_reach), profit=float(np.sum(native[tradable])),
                mean_profit=float(np.mean(native[fair])) if fair.any() else np.nan,
                follow_all=float(d.cash_follow[tradable].sum()),invert_all=float(d.cash_invert[tradable].sum()))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--incomplete",action="store_true")
    args=ap.parse_args()
    with np.load(DATA/"arrays.npz") as arr:
        y=pd.DataFrame({"origin_id":arr["origin_id"],"y_dir":arr["y_dir"][:,1],"y_break":arr["y_break"].ravel(),
                        "y_reach":arr["y_reach"][:,1],"p_break_external":arr["p_break"],"cash_follow":arr["cash_follow"],"cash_invert":arr["cash_invert"]})
    all_folds=json.loads((DATA/"folds.json").read_text(encoding="utf-8"))
    metadata=pd.read_parquet(DATA/"meta.parquet",columns=["origin_id","date","side","scale","family","signal_ns","session_bucket"])
    rows=[]; tuning=[]; trace=[]; gradients=[]
    for k in RECIPES:
        files=sorted((HERE/"runs"/k).glob("*/receipt.json"))
        if not files or (not args.incomplete and len(files)!=1+len(all_folds)):
            continue
        previous=None
        for file in files:
            rec=json.loads(file.read_text())
            epoch=rec["epoch"]
            if previous is not None:
                assert previous["test_start"]==rec["selection_source"]
                selection_metric="cash_side_ll" if RECIPES[k].trade_target else "side15_ll"
                prev_best=min(EPOCHS,key=lambda e:previous["by_epoch"][str(e)][selection_metric])
                assert prev_best==epoch
                validation_ll=previous["by_epoch"][str(prev_best)]["side15_ll"]
                with np.load(file.parent/"outputs.npz") as got:
                    f=pd.DataFrame(got["probs"][EPOCHS.index(epoch)],columns=got["columns"].tolist())
                    f["origin_id"]=got["origin_id"]
                f["fold"]=rec["test_start"]; f["fold_id"]=rec["fold_id"]; f["variant"]=k
                f["epoch"]=epoch; f["selected_from"]=previous["test_start"]; f["threshold"]=rec["gap"]
                p=f.p_trade if "p_trade" in f else f.p_follow
                f["action"]=np.where(np.abs(p-.5)<rec["gap"],0,np.where(p>=.5,1,-1))
                rows.append(f)
                tuning.append(dict(fold=rec["test_start"],recipe=k,val_fold=previous["test_start"],epoch=epoch,
                    threshold=rec["gap"],val_side15_ll=validation_ll,parameters=rec["parameters"],elapsed=rec["wall_seconds"]))
            for ep,metrics in rec["by_epoch"].items():
                trace.append(dict(fold=rec["test_start"],recipe=k,epoch=int(ep),**metrics))
            for step in rec["train_history"]:
                gradients.append(dict(fold=rec["test_start"],recipe=k,epoch=step["epoch"],lr=step["lr"],
                    **dict(zip(["side","reach","break","cash","economic_side"],step["loss"])),preclip_grad=step["grad_norm"],
                    **dict(zip(["grad_side","grad_reach","grad_break","grad_cash","grad_economic_side"],rec["first_batch_shared_gradient_norm"]))))
            previous=rec
    if not rows:
        return
    preds=pd.concat(rows,ignore_index=True)
    settings=pd.DataFrame(tuning).sort_values(["fold","val_side15_ll","recipe"])
    primary=settings[~settings.recipe.map(lambda k:bool(RECIPES[k].trade_target or RECIPES[k].past_weeks or RECIPES[k].seed_offset or RECIPES[k].teacher_source!="trees"))]
    selected=primary.drop_duplicates("fold")
    preds["recipe"]=preds.variant
    full_grid=(primary.recipe.nunique()==11 and primary.groupby("recipe").fold.nunique().eq(len(all_folds)).all())
    if full_grid or args.incomplete:
        chosen=preds.drop(columns="recipe").merge(selected[["fold","recipe"]],left_on=["fold","variant"],right_on=["fold","recipe"],validate="many_to_one")
        chosen["variant"]="adaptive" if full_grid else "adaptive_partial_grid"
        preds=pd.concat([preds,chosen],ignore_index=True)
    preds=preds.merge(y[["origin_id","p_break_external"]],on="origin_id",validate="many_to_one")
    preds["uses_external_break"]=preds.recipe.map(lambda v:RECIPES[v].external_break)
    preds["external_break_source"]=preds.recipe.map(lambda v:RECIPES[v].teacher_source)
    own_break=preds.recipe.eq("own_break")
    if own_break.any():
        alternate=pd.read_parquet(HERE/"own_break_teacher.parquet").set_index("origin_id")
        preds.loc[own_break,"p_break_external"]=alternate.loc[preds.loc[own_break,"origin_id"],"p_break_lstm"].to_numpy()
    assert not preds.duplicated(["origin_id","variant"]).any()
    assert (preds.selected_from<preds.fold).all()
    tmp=HERE/"predictions.tmp.parquet"; preds.to_parquet(tmp,index=False);os.replace(tmp,HERE/"predictions.parquet")
    frame=preds.merge(y.drop(columns=["p_break_external"]),on="origin_id",validate="many_to_one").merge(metadata,on="origin_id",validate="many_to_one")
    week=[]; summary=[]; subs=[]
    for (name,fold),g in frame.groupby(["variant","fold"]):
        week.append(dict(variant=name,fold=fold,**scores(g)))
    for name,g in frame.groupby("variant"):
        summary.append(dict(variant=name,**scores(g)))
        for key in ["scale","family","session_bucket"]:
            for value,group in g.groupby(key):
                subs.append(dict(variant=name,by=key,value=value,**scores(group)))
    pd.DataFrame(week).to_csv(HERE/"weekly_metrics.csv",index=False)
    pd.DataFrame(summary).to_csv(HERE/"candidate_summary.csv",index=False)
    pd.DataFrame(subs).to_csv(HERE/"conditional_metrics.csv",index=False)
    settings.to_csv(HERE/"weekly_settings.csv",index=False)
    catalog=[]
    for key,g in settings.groupby("recipe"):
        catalog.append({**RECIPES[key].config(),"scored_weeks":g.fold.nunique(),
                        "parameter_count":int(g.parameters.iat[0]),"mean_epoch":g.epoch.mean()})
    pd.DataFrame(catalog).to_csv(HERE/"recipe_catalog.csv",index=False)
    pd.DataFrame(trace).to_csv(HERE/"epoch_metrics.csv",index=False)
    pd.DataFrame(gradients).to_csv(HERE/"training_gradients.csv",index=False)
    selected.to_csv(HERE/"adaptive_recipe.csv",index=False)
    print("Predictions",len(preds),"origins",preds.origin_id.nunique(),"models",preds.variant.unique(),flush=True)


if __name__=="__main__": main()
