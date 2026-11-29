"""Thirty-epoch matched series. Each held-out diagnosis has a preceding validation series."""
import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import train
from network import BASE
from train import Data, HERE, SEED, fit_one


CHECKPOINTS=(2,4,6,8,12,16,20,24,30)
CASES=("long_curve_base","long_curve_low","long_curve_step")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    ap.add_argument("--configs",nargs="+",default=list(CASES),choices=CASES)
    ap.add_argument("--fold-ids",nargs="+",type=int,default=[0,14,29,43])
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    train.EPOCHS=CHECKPOINTS
    data=Data()
    settings={name:replace(BASE,name=name,lr=.0003 if name=="long_curve_low" else .001,
        step_lr=name=="long_curve_step",lr_period=8) for name in CASES}
    rows=[]; checkpoints=[]
    for idx in args.fold_ids:
        if idx>=len(data.folds): continue
        prior=data.inner if not idx else data.folds[idx-1]
        future=data.folds[idx]
        for name in args.configs:
            rule=settings[name]
            before=fit_one(data,rule,prior,None,SEED,args.device)
            observed=fit_one(data,rule,future,before,SEED,args.device)
            with np.load(HERE/"runs"/name/future["tag"]/"outputs.npz") as saved:
                predictions=saved["probs"]
            a,b=future["test_start_idx"],future["test_stop"]
            actual=data.exp_labels[a:b]
            assert before.get("device","cpu")==observed.get("device","cpu")
            for label,col,met in [("side",5,"side15_ll"),("reach",2,"reach15_ll"),("break",0,"break_ll")]:
                known=np.isfinite(actual[:,col]);y=actual[known,col]
                ep_causal=min(CHECKPOINTS,key=lambda e:before["by_epoch"][str(e)][met])
                ep_oracle=min(CHECKPOINTS,key=lambda e:observed["by_epoch"][str(e)][met])
                for ep in CHECKPOINTS:
                    p=predictions[CHECKPOINTS.index(ep),known,col]
                    checkpoints.append(dict(week=future["tag"],recipe=name,label=label,epoch=ep,
                        updates=int(np.ceil(future["train_stop"]/rule.batch))*ep,
                        train_lr=observed["train_history"][ep-1]["lr"],
                        prior_ll=before["by_epoch"][str(ep)][met],test_ll=observed["by_epoch"][str(ep)][met],
                        test_auc=float(roc_auc_score(y,p)) if np.unique(y).size==2 else np.nan,
                        known=len(y)))
                rows.append(dict(week=future["tag"],fold=idx,recipe=name,label=label,device=observed.get("device","cpu"),
                    prior_week=prior["tag"],known=len(y),chosen_epoch=ep_causal,
                    out_of_week_ll=observed["by_epoch"][str(ep_causal)][met],
                    test_oracle_epoch=ep_oracle,test_oracle_ll=observed["by_epoch"][str(ep_oracle)][met],
                    baseline6_ll=observed["by_epoch"]["6"][met],end30_ll=observed["by_epoch"]["30"][met]))
            pd.DataFrame(rows).to_csv(HERE/"long_curve_summary.csv",index=False)
            pd.DataFrame(checkpoints).to_csv(HERE/"long_curves.csv",index=False)


if __name__=="__main__": main()
