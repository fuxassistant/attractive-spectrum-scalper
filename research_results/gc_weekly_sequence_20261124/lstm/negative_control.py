"""Same training examples and step counts with shuffled training-only direction labels."""
import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from collect import auc
from network import BASE
from train import Data, EPOCHS, HERE, SEED, binary_loss, fit_one


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--threads",type=int,default=2)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    data=Data()
    original=data.targets[2].numpy().copy()
    recipe=replace(BASE,name="shuffled_side_control")
    rows=[]; cases=[]; weight_checks=[]
    for i in np.rint(np.linspace(0,len(data.folds)-1,4)).astype(int):
        fold=data.folds[i]
        base=HERE/"runs"/"base"
        prior=data.inner if i==0 else data.folds[i-1]
        prev=json.loads((base/prior["tag"]/"receipt.json").read_text())
        normal=json.loads((base/fold["tag"]/"receipt.json").read_text())
        n=fold["train_stop"]
        train=original[:n].copy()
        meta=data.meta.iloc[:n][["date","scale","family"]].copy()
        meta["known_pattern"]=(np.isfinite(train)*[1,2,4]).sum(axis=1)
        rng=np.random.default_rng(5331+i)
        perm=np.arange(n)
        for g in meta.groupby(["date","scale","family","known_pattern"],sort=False).indices.values():
            perm[g]=rng.permutation(g)
        synthetic=original.copy()
        synthetic[:n]=train[perm]
        assert np.array_equal(np.isfinite(original),np.isfinite(synthetic))
        assert np.array_equal(synthetic[n:],original[n:],equal_nan=True)
        data.targets[2]=torch.from_numpy(synthetic)
        ctrl=fit_one(data,recipe,fold,prev,SEED)
        assert normal["epoch"]==ctrl["epoch"]
        selected=EPOCHS.index(normal["epoch"])
        lo,hi=fold["test_start_idx"],fold["test_stop"]
        y=original[lo:hi,1]
        forecasts={}
        for name,model in [("real","base"),("permuted",recipe.name)]:
            with np.load(HERE/"runs"/model/fold["tag"]/"outputs.npz") as out:
                forecasts[name]=out["probs"][selected,:,5]
        out=dict(fold=fold["tag"],fold_id=int(i),epoch=normal["epoch"],train_rows=n,
                 train_known=int(np.isfinite(train[:,1]).sum()),train_labels_changed=int(np.sum(np.isfinite(train[:,1])&(train[:,1]!=synthetic[:n,1]))),
                 test_known=int(np.isfinite(y).sum()))
        for name,p in forecasts.items():
            out[name+"_ll"]=binary_loss(y,p)
            out[name+"_auc"]=auc(y,p)
        rows.append(out)
        cases.append(pd.DataFrame(dict(fold=fold["tag"],origin_id=data.ids[lo:hi],label=y,**forecasts)))
        data.targets[2]=torch.from_numpy(original)
        flat_recipe=replace(BASE,name="flat_weights_control",flat_weight=True)
        flat=fit_one(data,flat_recipe,fold,prev,SEED)
        assert flat["epoch"]==normal["epoch"]
        gm=data.meta.iloc[lo:hi]
        size=gm.groupby(["date","scale","family"]).origin_id.transform("count").to_numpy()
        k=gm[["date","scale","family"]].drop_duplicates().groupby("date").size()
        balanced=1/(size*gm.date.map(k).to_numpy())
        ymat=data.exp_labels[lo:hi]
        for model in ["base",flat_recipe.name]:
            with np.load(HERE/"runs"/model/fold["tag"]/"outputs.npz") as archived:
                prediction=archived["probs"][selected]
            for label,col in [("break",0),("reach15",2),("direction15",5)]:
                p=np.clip(prediction[:,col],1e-7,1-1e-7)
                actual=ymat[:,col]; okay=np.isfinite(actual)
                raw=-actual[okay]*np.log(p[okay])-(1-actual[okay])*np.log1p(-p[okay])
                for scope,weight in [("native",np.ones(len(gm))),("equal_day_mechanic",balanced)]:
                    ww=weight[okay]
                    weight_checks.append(dict(fold=fold["tag"],recipe=model,epoch=flat["epoch"],target=label,
                        evaluation_population=scope,known=int(okay.sum()),weight_mass=ww.sum(),
                        truth=np.average(actual[okay],weights=ww),forecast=np.average(p[okay],weights=ww),
                        ll=np.average(raw,weights=ww),brier=np.average((actual[okay]-p[okay])**2,weights=ww),
                        auc=roc_auc_score(actual[okay],p[okay],sample_weight=ww) if np.unique(actual[okay]).size==2 else np.nan))
    pd.DataFrame(rows).to_csv(HERE/"shuffled_control.csv",index=False)
    pd.concat(cases,ignore_index=True).to_parquet(HERE/"shuffled_control.parquet",index=False)
    pd.DataFrame(weight_checks).to_csv(HERE/"population_gradient.csv",index=False)


if __name__=="__main__": main()
