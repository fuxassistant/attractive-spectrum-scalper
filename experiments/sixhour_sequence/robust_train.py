"""Matched factorial GRU experiment with calendar-balanced gradients and robust tail loss."""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from .dataset import OUT
from .paths_model import streams
from .train import BATCH,EPOCHS,SEEDS,SCORES,Model,model_digest,prepare,predict,train_epochs


VARIANTS=("original","calendar","huber","calendar_huber")


def calendar_weights(f,idx):
    a=f.iloc[idx][["day","id","n"]].copy()
    a["week"]=pd.to_datetime(a.day).dt.to_period("W-SUN")
    a["first"]=a.n.eq(1)
    dates=a.groupby("week").day.transform("nunique")
    strata=a.groupby("day")["first"].transform("nunique")
    n=a.groupby(["day","first"]).id.transform("size")
    weight=1/(dates*strata*n)
    w=np.ones(len(f),dtype=np.float32)
    w[idx]=(weight/weight.mean()).to_numpy(dtype=np.float32)
    return w


def loss(pred,y,w,robust):
    observed=torch.isfinite(y)
    actual=torch.nan_to_num(y)
    bins=F.binary_cross_entropy_with_logits(pred[:,:3],actual[:,:3],reduction="none")
    diff=pred[:,3:]-actual[:,3:]
    squares=diff.square()
    if robust:
        tail=diff[:,1].abs()
        cost=torch.where(tail<=1,tail.square(),2*tail-1)
        squares=torch.stack([squares[:,0],cost,squares[:,2],squares[:,3]],dim=1)
    e=torch.cat([bins,squares],dim=1)
    weight=observed*w[:,None]
    return ((e*weight).sum(0)/weight.sum(0).clamp_min(1e-8)).mean()


def fit(model,data,index,seed,w,robust):
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.025)
    weight=torch.from_numpy(w)
    rng=np.random.default_rng(seed)
    model.train()
    for _ in range(EPOCHS):
        shuffled=rng.permutation(index)
        for i in range(0,len(index),BATCH):
            sel=shuffled[i:i+BATCH]
            opt.zero_grad(set_to_none=True)
            error=loss(model(*data.batch(sel)),data.y[sel],weight[sel],robust)
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()


def run(tag):
    torch.set_num_threads(2)
    f=pd.read_parquet(OUT/"paths.parquet")
    tr=np.flatnonzero(f.split.eq("train"));ix=np.arange(len(f))
    X=streams(f)
    data,norm=prepare(f,X,tr)
    weights=calendar_weights(f,tr) if tag.startswith("calendar") else np.ones(len(f),dtype=np.float32)
    forecasts=[];states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        m=Model(data,"gru")
        if tag=="original": train_epochs(m,data,tr,EPOCHS,.0015,seed)
        else: fit(m,data,tr,seed,weights,"huber" in tag)
        states.append(m.state_dict())
        forecasts.append(predict(m,data,ix))
        print(tag,seed,"fit",flush=True)
    digest=model_digest(states)
    if tag=="original":
        archived=torch.load(OUT/"gru.pt",map_location="cpu",weights_only=True)
        assert digest==model_digest(archived["states"]),"Different baseline optimization"
    else:
        torch.save(dict(mode="gru",seeds=SEEDS,states=states,normalizers=[(n.center.tolist(),n.scale.tolist()) for n in norm],
                        training_end=f.loc[tr,"day"].max()),OUT/("robust_"+tag+".pt"))
    first=f.n.eq(1).to_numpy()
    output=[];cuts=[]
    for name,values in [*(zip(map(str,SEEDS),forecasts)),("ensemble",np.mean(forecasts,axis=0))]:
        threshold_rows={"seed":name}
        for j,col in enumerate(SCORES):
            for q in [.25,.75]:
                threshold_rows[col+"_q"+str(int(100*q))]=float(np.quantile(values[tr[first[tr]],j],q))
        cuts.append(threshold_rows)
        frame=f[["id","day","signal","n","split"]].copy()
        for j,col in enumerate(SCORES): frame[col]=values[:,j]
        frame["seed"]=name;frame["variant"]=tag
        output.append(frame[~f.split.eq("train")])
    pd.concat(output).to_parquet(OUT/("robust_"+tag+"_pred.parquet"),index=False)
    (OUT/("robust_"+tag+"_receipt.json")).write_text(json.dumps(dict(variant=tag,seeds=SEEDS,epochs=EPOCHS,
        training_rows=len(tr),weight_range=[float(weights[tr].min()),float(weights[tr].max())],states_sha=digest,
        thresholds=cuts),indent=2),encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("variant",choices=VARIANTS)
    with threadpool_limits(limits=2):run(cli.parse_args().variant)
