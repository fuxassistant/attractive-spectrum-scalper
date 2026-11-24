"""Three policy changes versus FOLLOW, each with its own saved-loss and gain targets."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
SIDE=HERE.parent
CROSS=SIDE.parent
sys.path.insert(0,str(CROSS.parent/"small_models"))
import study
spec=importlib.util.spec_from_file_location("cross_fit",CROSS/"train.py")
cross=importlib.util.module_from_spec(spec);spec.loader.exec_module(cross)
ACTIONS=["inverse_original","inverse_own","wait"]


class Controller(study.Panel):
    def __init__(self,seq_width,ctx_width,arch):
        super().__init__(seq_width,ctx_width,arch)
        del self.side
        del self.cash
        self.changes=nn.Sequential(nn.Linear(38,28),nn.SiLU(),nn.Linear(28,6))

    def forward(self,raw,valid,ctx,risk):
        state=self.encode(raw,valid,ctx)
        changes=self.changes(torch.cat([state,risk],1)).view(-1,3,2)
        return changes,self.event(state)


def data():
    d=study.data(study.DATA)
    d["mask_index"]=json.loads((study.DATA/"schema.json").read_text())["channels"].index("observed")
    marks=pd.read_parquet(CROSS/"labels.parquet").set_index("origin_id").loc[d["ids"]]
    alt=pd.read_parquet(SIDE/"marks.parquet",columns=["origin_id","inverse"]).set_index("origin_id").loc[d["ids"]]
    risk=np.load(study.HERE/"early_risk.npz")
    np.testing.assert_array_equal(risk["origin_id"],d["ids"])
    d["p"]=risk["p"]
    cross.prepare(d,5,marks,d["local"])
    f=marks.follow_5.to_numpy().astype(np.float32)
    a=np.stack([marks.opp_5,alt.inverse,np.zeros(len(f))],axis=1).astype(np.float32)
    true=np.stack([np.clip(-f,0,12)[:,None]-np.clip(-a,0,12),
                   np.clip(a,0,12)-np.clip(f,0,12)[:,None]],axis=-1)
    d["changes"]=true/3.
    cash=np.column_stack([f,a[:,:2]])
    d["events"]=np.column_stack([np.where(np.isfinite(cash).all(1),cash.max(1)>=1.,np.nan),risk["y"]]).astype(np.float32)
    return d


def train(d,arch):
    dest=HERE/arch
    dest.mkdir(exist_ok=True)
    rng=np.random.default_rng(81013);torch.manual_seed(81013)
    net=Controller(d["seq"].shape[-1]*2,d["local"].shape[1]*2,arch)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.003)
    start=0
    issued,logs=[],[]
    for fold in d["folds"]:
        j=fold["fold_id"];end=fold["train_stop"]
        new=np.arange(start,end);cap=24576 if j==0 else 8192
        if len(new)>cap:new=rng.choice(new,cap,replace=False)
        old=rng.choice(start,min(len(new),start),replace=False) if start else np.empty(0,np.int64)
        pool=np.r_[new,old];net.train()
        losses=[]
        for _ in range(4 if j==0 else 2):
            order=rng.permutation(pool)
            for k in range(0,len(order),256):
                ix=order[k:k+256]
                changes,events=net(*study.tensor_batch(d,ix,True))
                v=torch.from_numpy(d["changes"][ix]);ev=torch.from_numpy(d["events"][ix])
                valid=v.isfinite();observed=ev.isfinite()
                reg=((changes-v.nan_to_num()).square()*valid).sum()/valid.sum().clamp_min(1)
                cls=(F.binary_cross_entropy_with_logits(events,ev.nan_to_num(),reduction="none")*
                     observed).sum()/observed.sum().clamp_min(1)
                loss=reg+.3*cls
                optimizer.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3.);optimizer.step()
                losses.append([reg.item(),cls.item()])
        net.eval()
        lo,hi=fold["test_start_idx"],fold["test_stop"]
        with torch.inference_mode():
            for k in range(lo,hi,512):
                ix=np.arange(k,min(hi,k+512));v,ev=net(*study.tensor_batch(d,ix,True))
                fields={"origin_id":d["ids"][ix],"fold":j,"p_opportunity":ev[:,0].sigmoid().numpy(),
                        "p_break":ev[:,1].sigmoid().numpy()}
                v=v.numpy()*3.
                for a,action in enumerate(ACTIONS):
                    fields[action+"_saved"]=v[:,a,0];fields[action+"_gain"]=v[:,a,1]
                issued.append(pd.DataFrame(fields))
        if j in [0,21,43]:
            torch.save(net.state_dict(),dest/f"fold{j}.pt")
        logs.append(dict(fold=j,new=len(new),replay=len(old),updates=len(losses),value_loss=np.mean(losses,axis=0)[0],
                         auxiliary_loss=np.mean(losses,axis=0)[1]))
        if j%10==0:print(arch,j,flush=True)
        start=end
    pd.concat(issued,ignore_index=True).to_parquet(dest/"predictions.parquet",index=False)
    pd.DataFrame(logs).to_csv(dest/"fits.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arch",nargs="+",choices=["ssd","lstm"])
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=data()
    for name in args.arch:
        train(d,name)
