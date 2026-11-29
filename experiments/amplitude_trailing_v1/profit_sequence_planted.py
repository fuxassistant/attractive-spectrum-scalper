"""Matched synthetic control. Only the relative ordering of two observed streams carries reward."""
import argparse
import json
from pathlib import Path

from . import profit_sequence_model as M
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from .profit_sequence_data import DEST


def twins(n,seed,mode,ordered=True,planted=True):
    rng=np.random.default_rng(seed)
    seq=[]
    static=[]
    lab=[]
    # Four siblings have exactly the same bag of complete rows and identical endpoint / geometry.
    # Price order alone and pressure order alone are exactly balanced in both reward classes.
    for _ in range(n):
        base=rng.normal(0,.15,(60,2)).astype("float32")
        k=int(rng.integers(8,49))
        shape=rng.normal(0,1,4).astype("float32")
        labels=[0,1,1,0]
        if not planted:
            rng.shuffle(labels)
        for i,(pressure,price) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
            s=base.copy()
            s[[k,k+1,k+3,k+4]]=np.asarray([[0,pressure],[price,0],[0,-pressure],[-price,0]])*3
            if not ordered:
                s[:-1]=s[rng.permutation(59)]
            if mode=="price":
                s=s[:,[0]]
            if mode=="flow":
                s=s[:,[1]]
            seq.append(s)
            static.append(shape)
            lab.append(labels[i])
    return torch.tensor(np.stack(seq)),torch.tensor(np.stack(static)),torch.tensor(lab,dtype=torch.float32)


def run_trial(arch,mode,order,plant,groups,seed):
    M.configure(seed,"cpu")
    torch.set_num_threads(1)
    x,s,y=twins(groups,seed,mode,order,plant)
    v,vs,vy=twins(300,seed+17,mode,order,plant)
    c=dict(arch=arch,hidden=24,seconds=60)
    model=M.TemporalNet(x.shape[2],s.shape[1],c)
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.001)
    # Fixed epochs, no model/reward selection on the generated held-out sample.
    for epoch in range(16):
        model.train()
        for ix in torch.randperm(len(x)).split(128):
            out=model(x[ix],s[ix])[:,1,0]
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(out,y[ix]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
    model.eval()
    with torch.no_grad():
        p=torch.cat([model(v[i:i+256],vs[i:i+256])[:,1,0].sigmoid() for i in range(0,len(v),256)]).numpy()
    label=vy.numpy().astype(bool)
    play=p>=.5
    cash=np.where(play,np.where(label,.5,-.5),0.)
    return dict(arch=arch,mode=mode,ordered=order,planted=plant,seed=seed,train_groups=groups,
        heldout_groups=300,auc=float(roc_auc_score(label,p)),brier=float(((p-label)**2).mean()),
        fraction_play=float(play.mean()),mean_payout=float(cash.mean()))


def main(root):
    out=Path(root)/"planted"
    out.mkdir(parents=True,exist_ok=True)
    variants=[]
    for arch in ["summary","cnn","gru","transformer"]:
        for groups in [128,512,1536]:
            variants.append((arch,"joint",True,True,groups,319))
        variants.append((arch,"joint",True,False,512,319))
    for mode,order in [("joint",False),("price",True),("flow",True)]:
        variants.append(("cnn",mode,order,True,512,319))
    records=[]
    for args in variants:
        path=out/("-".join(str(x) for x in args)+".json")
        if not path.exists():
            result=run_trial(*args)
            path.write_text(json.dumps(result,indent=2),encoding="utf8")
            print(args,round(result["auc"],4),flush=True)
        records.append(json.loads(path.read_text()))
        pd.DataFrame(records).to_csv(out/"results.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=DEST)
    main(parser.parse_args().root)
