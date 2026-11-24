"""Finish priority hyperparameters with an identical GPU expanding-window reference."""
import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from execution_cohort import summarize
from network import RECIPES, MarketLSTM
from pipeline import DEADLINE
from train import DATA, EPOCHS, HERE, SEED, Data, fit_one, predict


def full_series(data, key):
    recipe = replace(RECIPES[key], name="control_cuda_"+key)
    data.set_teacher(recipe)
    previous = None
    output = []
    checked = []
    for fold in [data.inner, *data.folds]:
        if time.time() > DEADLINE-180:
            break
        info = fit_one(data, recipe, fold, previous, SEED+recipe.seed_offset, "cuda")
        path = HERE/"runs"/recipe.name/fold["tag"]
        if previous is not None:
            metric="cash_side_ll" if recipe.trade_target else "side15_ll"
            assert info["epoch"] == min(EPOCHS, key=lambda e: previous["by_epoch"][str(e)][metric])
            assert info["selection_source"] == previous["test_start"]
            with np.load(path/"outputs.npz") as saved:
                p=saved["probs"][EPOCHS.index(info["epoch"])]
                frame=pd.DataFrame(p,columns=saved["columns"].tolist())
                frame["origin_id"]=saved["origin_id"]
            score=frame["p_trade"] if recipe.trade_target else frame["p_follow"]
            frame["action"]=np.where(abs(score-.5)>=info["gap"],np.where(score>=.5,1,-1),0)
            frame["fold"]=fold["tag"];frame["epoch"]=info["epoch"];frame["threshold"]=info["gap"]
            output.append(frame)
            if fold["fold_id"] in [0,14,29,43]:
                lo,hi=fold["test_start_idx"],fold["test_stop"]
                checkpoint=torch.load(path/"weights.pt",map_location="cuda",weights_only=True)
                model=MarketLSTM(checkpoint["seq_size"],checkpoint["static_size"],recipe).cuda()
                model.load_state_dict(checkpoint["state"])
                seq,static=data.normalized(fold,start=lo,end=hi)
                replay=predict(model,seq.cuda(),static.cuda(),data.p[lo:hi].cuda(),0,hi-lo,data.scale[lo:hi])
                np.testing.assert_allclose(p,replay,atol=1e-5,rtol=2e-5)
                checked.append(dict(fold=fold["tag"],n=len(p),delta=float(abs(p-replay).max())))
        previous=info
    if not output:return
    result=pd.concat(output,ignore_index=True)
    reference=pd.read_parquet(HERE/"execution_cohort.parquet")
    reference=reference[reference.model.eq("physical_balanced")&reference.fold.isin(result.fold.unique())].copy()
    assert len(reference)==len(result)
    for fold,g in reference.groupby("fold"):
        info=json.loads((HERE/"runs"/"cohort_cuda_physical_balanced"/fold/"receipt.json").read_text())
        reference.loc[g.index,"threshold"]=info["gap"]
        reference.loc[g.index,"action"]=np.where(abs(g.p_follow-.5)>=info["gap"],np.where(g.p_follow>=.5,1,-1),0)
    selected=reference.copy();selected["model"]=key
    columns=["action","epoch","threshold","p_follow","p_reach","p_break","ev_follow","ev_invert"]
    reindexed=result.set_index("origin_id").loc[selected.origin_id]
    assert np.array_equal(reindexed.fold,selected.fold)
    for col in columns:selected[col]=reindexed[col].to_numpy()
    joined=pd.concat([reference,selected],ignore_index=True)
    prefix="gpu_"+key
    joined.to_parquet(HERE/(prefix+".parquet"),index=False)
    summarize(joined,prefix,"physical_balanced",[key])
    (HERE/(prefix+"_verification.json")).write_text(json.dumps(dict(weeks=result.fold.nunique(),
        rows=len(result),device=torch.cuda.get_device_name(),replays=checked),indent=2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--configs",nargs="+",default=["small_batch","own_break"],choices=list(RECIPES))
    args=ap.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    data=Data()
    for key in args.configs:full_series(data,key)


if __name__=="__main__":main()
