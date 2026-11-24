"""Paired sequential optimization with identical instances, initial weights, dropout and optimization budget."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"small_models"))
import study

TARGETS=("raw","residual")
BATCH=128


def checksum(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def state_sum(model):
    h=hashlib.sha256()
    for key,v in model.state_dict().items():
        h.update(key.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def load():
    d=pd.read_parquet(HERE/"rows.parquet")
    a=np.load(HERE/"inputs.npz");cfg=json.loads((HERE/"layout.json").read_text())
    np.testing.assert_array_equal(d.origin_id,a["origin_id"])
    stop=cfg["folds"][0]["train"]
    seq,local=a["seq"],a["static"]
    risk=a["prior"];valid=seq[:,:,-1]>0
    assert np.all(np.diff(valid.astype(np.int8),axis=1)>=0)
    prior=np.stack([np.nan_to_num(2*risk-1),np.isfinite(risk)],axis=1).astype(np.float32)
    # Give the same fast-break score to side, opportunity and signed-money heads.
    local=np.column_stack([local,prior])
    norm_seq=study.norm_fit(seq[:stop]);norm_static=study.norm_fit(local[:stop])
    x=[study.apply_norm(seq,norm_seq),torch.from_numpy(valid),study.apply_norm(local,norm_static),torch.from_numpy(prior)]
    vals=np.round(d[["real_drift","residual","midnull"]].to_numpy(),8)
    both=d.paired.to_numpy()
    first=both & (np.arange(len(d))<stop)
    scale=float(np.median(np.abs(vals[first,:2]).ravel()))
    assert scale>0 and np.isfinite(vals[both]).all()
    outputs={}
    for j,key in enumerate((*TARGETS,"midnull")):
        v=vals[:,j]
        side=np.sign(v)*.5+.5
        labels=np.column_stack([side,np.clip(v/scale,-4.,4.),d.material,a["fast_y"]]).astype(np.float32)
        outputs[key]=torch.from_numpy(labels)
    return d,cfg,x,outputs,both,scale


def loss(outputs, y):
    events,side,parts=outputs
    price=parts[:,0]-parts[:,1]
    side_loss=F.binary_cross_entropy_with_logits(side,y[:,0])
    signed=F.smooth_l1_loss(price,y[:,1],beta=.75)
    size=F.smooth_l1_loss(parts.sum(1),y[:,1].abs(),beta=.75)
    material=F.binary_cross_entropy_with_logits(events[:,0],y[:,2])
    ok=y[:,3].isfinite()
    fast=F.binary_cross_entropy_with_logits(events[:,1],torch.nan_to_num(y[:,3]),reduction="none")
    fast=(fast*ok).sum()/ok.sum().clamp_min(1)
    return side_loss+.65*signed+.12*size+.25*material+.12*fast


def forecast(model,x,index,scale):
    model.eval();pred=[]
    with torch.inference_mode():
        for ix in np.array_split(index,max(1,int(np.ceil(len(index)/256)))):
            ev,side,cash=model(*(a[ix] for a in x))
            pred.append(np.column_stack([side.sigmoid().numpy(),(cash[:,0]-cash[:,1]).numpy()*scale,
                                         ev[:,0].sigmoid().numpy()]))
    return np.concatenate(pred)


def run(arch,seed,component=False):
    d,cfg,x,y,both,scale=load()
    dest=(HERE/"components" if component else HERE)/f"{arch}_{seed}";dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model=study.Panel(x[0].shape[-1],x[2].shape[-1],arch)
    if arch=="lstm":
        # The previous comparison deliberately held the LSTM core fixed. Two actual seeds are needed here.
        for m in model.sequence.modules():
            if isinstance(m,(nn.Linear,nn.LSTM)):m.reset_parameters()
    model.cash=nn.Linear(36,2)
    nets={"midnull":model} if component else {"raw":model,"residual":copy.deepcopy(model)}
    base=state_sum(model)
    assert all(base==state_sum(net) for net in nets.values())
    opts={k:torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.003) for k,net in nets.items()}
    rng=np.random.default_rng(seed)
    before=0;preds=[];receipt=[];history={k:[] for k in nets}
    for fold in cfg["folds"]:
        j=fold["fold"];stop=fold["train"];outside=np.arange(fold["start"],fold["stop"])
        assert (d.mature_ns.iloc[:stop]<d.signal_ns.iat[outside[0]]).all()
        recent=np.flatnonzero(both[before:stop])+before
        past=np.flatnonzero(both[:before])
        replay=rng.choice(past,size=min(len(recent),len(past)),replace=False)
        pool=np.r_[recent,replay]
        epochs=12 if j==0 else 4
        dig=hashlib.sha256();losses={k:[] for k in nets};grad={k:[] for k in nets}
        for net in nets.values():net.train()
        for ep in range(epochs):
            permutation=rng.permutation(pool);dig.update(permutation.tobytes())
            for b,start in enumerate(range(0,len(permutation),BATCH)):
                ix=permutation[start:start+BATCH];batch=[q[ix] for q in x]
                for target,net in nets.items():
                    torch.manual_seed(seed + j*1_000_000 + ep*10_000 + b)
                    out=net(*batch);val=loss(out,y[target][ix])
                    opts[target].zero_grad(set_to_none=True);val.backward()
                    g=nn.utils.clip_grad_norm_(net.parameters(),3.)
                    assert val.isfinite() and torch.isfinite(g)
                    opts[target].step();losses[target].append(float(val.detach()));grad[target].append(float(g))
        for target,net in nets.items():
            pred=forecast(net,x,outside,scale)
            if history[target]:
                calibr=np.vstack(history[target][-4:])
            else:
                # October references are predictions on already observed examples under the fitted first generation.
                calibr=forecast(net,x,np.arange(stop),scale)
            conf=np.abs(pred[:,0]-.5); old_conf=np.abs(calibr[:,0]-.5)
            threshold=float(np.quantile(old_conf,.8))
            dollars=np.abs(pred[:,1]);old_dollars=np.abs(calibr[:,1])
            meta=d.iloc[outside][["origin_id","fold_id"]].copy()
            meta["p_side"],meta["gross_est"],meta["p_material"]=pred.T
            meta["ask_side"]=conf>=threshold
            meta["ask_money"]=dollars>=float(np.quantile(old_dollars,.8))
            meta["target"]=target;meta["arch"]=arch;meta["seed"]=seed
            preds.append(meta);history[target].append(pred)
            receipt.append(dict(fold=j,target=target,arch=arch,seed=seed,target_scale=scale,
                initial_weights=base,final_weights=state_sum(net),sample_order=dig.hexdigest()[:16],
                trained_new=len(recent),old_replay=len(replay),train_pairs=len(pool),epochs=epochs,updates=len(losses[target]),
                batch=BATCH,lr=.0007,dropout=.12,params=sum(p.numel() for p in net.parameters()),mean_loss=np.mean(losses[target]),
                mean_grad=np.mean(grad[target]),calibration_n=len(calibr),conf_q80=threshold,value_q80=float(np.quantile(old_dollars,.8)),
                train_max_mature_ns=fold["last_train_maturity"],first_score_ns=fold["time"]))
            if j in (0,43):
                torch.save(dict(model=net.state_dict(),arch=arch,seed=seed,target=target,fold=j,scale=scale),dest/f"{target}_week{j}.pt")
        before=stop
        if j % 8==0:print(arch,seed,j,"train",len(pool),"updates",len(next(iter(losses.values()))),flush=True)
    out=pd.concat(preds,ignore_index=True)
    assert len(out)==len(nets)*14801 and not out.duplicated(["origin_id","target"]).any()
    out.to_parquet(dest/"predictions.parquet",index=False)
    pd.DataFrame(receipt).to_csv(dest/"fits.csv",index=False)
    print("done",arch,seed,flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("arch",choices=["lstm","ssd"])
    arg.add_argument("--seeds",type=int,nargs="+",default=[81403,81409])
    arg.add_argument("--midnull-only",action="store_true");a=arg.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for seed in a.seeds:run(a.arch,seed,a.midnull_only)
