"""A gated policy target with explicit no-effect, positive and negative outcome masses.

The shared-sign variant admits mixed gates. It learns a prior over four possible
menu-wide patterns, then an arm's chance of being nonzero within that pattern.
No gate-level pattern or future activation enters the controller's inputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from .profit_sequence_data import DEST,SOURCE,ORDERS,save_json
from experiments.amplitude_oracle_v1.run import sha256
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def warped_paths(seq,clock):
    """Represent the same 90s past with thirty tokens, either evenly spaced or by native quote count."""
    if clock=="wall":
        return seq
    if clock not in ("uniform90","activity90"):
        raise ValueError(clock)
    n,t,f=seq.shape
    out=np.empty((n,30,f),dtype=np.float32)
    if clock=="uniform90":
        out[:]=seq[:,np.round(np.linspace(0,t-1,30)).astype(int)]
        return out
    for a in range(0,n,1800):
        raw=seq[a:a+1800]
        # Add one unit per second to preserve exposure to quiet histories, plus observed number of updates.
        inc=np.nan_to_num(np.expm1(raw[:,:,M.PRICE.index("quote_count_log")]),nan=0.)
        counts=np.cumsum(1+np.maximum(0,inc),axis=1)
        levels=counts[:,:1]+(counts[:,-1:]-counts[:,:1])*np.linspace(0,1,30)
        for j in range(len(raw)):
            ix=np.searchsorted(counts[j],levels[j],side="left").clip(0,t-1)
            out[a+j]=raw[j,ix]
    return out


class Hurdle(nn.Module):
    def __init__(self,nchannels,nstatic,cfg):
        super().__init__()
        self.base=M.TemporalNet(nchannels,nstatic,cfg)
        self.outputs=nn.Linear(M.N_ARM*M.N_TASK,M.N_ARM*12+4)
        self.shared=cfg["shared"]

    def forward(self,x,s):
        z=self.outputs(self.base(x,s).flatten(1))
        a=z[:,:-4].reshape(len(x),M.N_ARM,12)
        regime=F.softmax(z[:,-4:],dim=-1)  # none, only harm, only benefit, mixed
        if self.shared:
            both=F.softmax(a[:,:,2:5],dim=-1)
            pos=regime[:,[2]]*a[:,:,0].sigmoid()+regime[:,[3]]*both[:,:,2]
            neg=regime[:,[1]]*a[:,:,1].sigmoid()+regime[:,[3]]*both[:,:,0]
            prob=torch.stack([neg,(1-pos-neg).clamp(min=1e-7),pos],-1)
        else:
            prob=F.softmax(a[:,:,:3],dim=-1)
        amount=F.softplus(a[:,:,5:7])
        risk=a[:,:,7:9]
        events=a[:,:,9:12]
        return prob,amount,risk,events,regime


def pay_output(values,scale):
    prob,amount,risk,events,_=values
    amount=amount*scale["amount"]
    uplift=prob[:,:,2]*amount[:,:,1]-prob[:,:,0]*amount[:,:,0]
    risk=risk*scale["risk_sd"]+scale["risk_mean"]
    p=torch.cat([uplift[:,:,None],risk,events.sigmoid()],dim=-1)
    return p


def hurdle_loss(values,y,scale,cfg):
    prob,amount,risk,events,regime=values
    d=y[:,:,0]
    eps=1e-5
    kind=torch.where(d>eps,2,torch.where(d < -eps,0,1))
    sign_nll=-(prob.clamp(min=1e-7).log().gather(2,kind[:,:,None]).squeeze(2))[:,1:].mean(1)
    actual=d.abs()[:,:,None]/scale["amount"]
    masks=torch.stack([kind==0,kind==2],-1)
    magnitude=((amount-actual).square()*masks/scale["prevalence"])[:,1:].mean(dim=(1,2))
    r=((risk-(y[:,:,1:3]-scale["risk_mean"])/scale["risk_sd"]).square())[:,1:].mean(dim=(1,2))
    ev=F.binary_cross_entropy_with_logits(events,y[:,:,3:6],reduction="none").mean(dim=(1,2))
    predicted=pay_output(values,scale)[:,:,0]
    auxiliary=(((predicted-d)/scale["delta_sd"]).square())[:,1:].mean(1)
    has_pos=kind.eq(2).any(1)
    has_neg=kind.eq(0).any(1)
    classes=has_pos.long()*2+has_neg.long()
    structure=-regime.clamp_min(1e-7).log().gather(1,classes[:,None]).squeeze(1)
    return .35*sign_nll + .22*magnitude + .12*r + .15*ev + .16*auxiliary + (.08*structure if cfg["shared"] else 0)


def property_scales(y):
    d=y[:,:,0]
    sign=np.stack([d < -1e-5,d>1e-5],axis=-1)
    counts=sign.sum(0)
    amount=np.sum(np.abs(d[:,:,None])*sign,axis=0)/np.maximum(counts,1)
    return {"amount":np.maximum(amount,.08).astype("float32"),
            "prevalence":np.maximum(counts/len(y),.04).astype("float32"),
            "risk_mean":y[:,:,1:3].mean(0),"risk_sd":np.maximum(y[:,:,1:3].std(0),.15),
            "delta_sd":np.maximum(d.std(0),.15)}


@torch.no_grad()
def infer_hurdle(model,x,s,table):
    model.eval()
    parts=[]
    category=[]
    for i in range(0,len(x),384):
        outs=model(x[i:i+384],s[i:i+384])
        parts.append(pay_output(outs,table))
        category.append(outs[0])
    p=torch.cat(parts).cpu().numpy()
    p[:,0,:4]=0
    return p,torch.cat(category).cpu().numpy()


def fit_hurdle(meta,seq,y,fit_idx,tune_idx,cfg,folder,device):
    M.configure(cfg["seed"],device)
    if device=="cpu":
        torch.set_num_threads(1)
    folder.mkdir(parents=True,exist_ok=True)
    identity=dict(cfg=cfg,device=device,source=sha256(Path(__file__)),model_src=sha256(Path(M.__file__)),
        train_dates=sorted(meta.iloc[fit_idx].date.unique()),tune_dates=sorted(meta.iloc[tune_idx].date.unique()),
        counts=[len(fit_idx),len(tune_idx)])
    p=folder/"fit.json"
    if p.exists() and json.loads(p.read_text())!=identity:
        raise RuntimeError("Hurdle identity mismatch")
    save_json(p,identity)
    scale=M.make_scaler(meta,seq,fit_idx,cfg)
    props=property_scales(y[fit_idx])
    np.savez(folder/"sca.npz",**scale,**props)
    table={k:T.torch_data(v,device) for k,v in props.items()}
    x,s=T.arrays(meta,seq,fit_idx,cfg,scale,device)
    xt,st=T.arrays(meta,seq,tune_idx,cfg,scale,device)
    yf=T.torch_data(y[fit_idx],device)
    yv=T.torch_data(y[tune_idx],device)
    w=T.torch_data(T.session_weights(meta.iloc[fit_idx].date.to_numpy()),device)
    wt=T.torch_data(T.session_weights(meta.iloc[tune_idx].date.to_numpy()),device)
    model=Hurdle(x.shape[2],s.shape[1],cfg).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=.002)
    history=[]
    best,stale=1e9,0
    resume=folder/"resume.pt"
    if resume.exists():
        last=torch.load(resume,map_location=device,weights_only=False)
        history,best,stale=last["history"],last["best"],last["stale"]
        model.load_state_dict(last["model"])
        optim.load_state_dict(last["optimizer"])
    if not (folder/"complete.json").exists():
        for epoch in range(len(history),cfg["epochs"]):
            if stale>=cfg["patience"]:
                break
            begin=time.perf_counter()
            model.train()
            torch.manual_seed(cfg["seed"]+epoch)
            order=np.random.default_rng(cfg["seed"]*313+epoch).permutation(len(x))
            trainloss=[]
            for j in range(0,len(x),cfg["batch"]):
                ix=torch.as_tensor(order[j:j+cfg["batch"]],device=device)
                err=(hurdle_loss(model(x[ix],s[ix]),yf[ix],table,cfg)*w[ix]).mean()
                optim.zero_grad(set_to_none=True)
                err.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                optim.step()
                trainloss.append(err.detach())
            model.eval()
            with torch.no_grad():
                errs=[]
                for j in range(0,len(xt),384):
                    err=hurdle_loss(model(xt[j:j+384],st[j:j+384]),yv[j:j+384],table,cfg)
                    errs.append(err*wt[j:j+384])
                val=float(torch.cat(errs).mean())
            if not np.isfinite(val):
                raise ValueError("Nonfinite hurdle loss")
            history.append(dict(epoch=epoch+1,train_loss=float(torch.stack(trainloss).mean()),
                                inner_loss=val,seconds=time.perf_counter()-begin))
            if val<best-1e-5:
                best,stale=val,0
                T.atomic_torch(model.state_dict(),folder/"model.pt")
            else:
                stale+=1
            T.atomic_torch(dict(history=history,best=best,stale=stale,model=model.state_dict(),optimizer=optim.state_dict()),resume)
        pd.DataFrame(history).to_csv(folder/"epochs.csv",index=False)
        save_json(folder/"complete.json",dict(epochs=len(history),inner_loss=best,seconds=sum(h["seconds"] for h in history)))
    model.load_state_dict(torch.load(folder/"model.pt",map_location=device,weights_only=True))
    return model,scale,table


def predict(meta,seq,rows,cfg,bundle,device):
    model,scale,table=bundle
    p=[]
    cats=[]
    for a in range(0,len(rows),2000):
        x,s=T.arrays(meta,seq,rows[a:a+2000],cfg,scale,device)
        qs,pc=infer_hurdle(model,x,s,table)
        p.append(qs);cats.append(pc)
    return np.concatenate(p),np.concatenate(cats)


def train_trial(meta,seq,y,raw,known,cfg,fold,root,device):
    folder=root/"hurdle_cv"/(cfg["arch"]+"-"+M.signature(cfg))/fold
    if (folder/"scored.json").is_file():
        return
    a,b=T.FOLDS[fold]
    fit,inner,val=T.split_indices(meta,known,a,b,cfg["subset"])
    net=fit_hurdle(meta,seq,y,fit,inner,cfg,folder,device)
    p,cats=predict(meta,seq,val,cfg,net,device)
    v=meta.iloc[val].reset_index(drop=True)
    prior=T.fit_prior(meta,raw,y,fit)
    stats,diag,sel=T.metrics(v,raw[val],p,y[val],known[val],prior)
    f=v[M.KEY+["gate_ns"]].copy()
    for k,arm in sel.items():
        f["arm_"+k]=arm
        f["delta_"+k]=raw[val,arm,0]-raw[val,0,0]
    f.to_parquet(folder/"blocked_decisions.parquet",index=False)
    kk=known[val]
    true_delta=y[val[kk],1:,0]
    cats_known=cats[kk,1:]
    sign=np.where(true_delta>1e-5,2,np.where(true_delta< -1e-5,0,1))
    observed=np.take_along_axis(cats_known,sign[:,:,None],axis=2).squeeze(2)
    stat=dict(cfg=cfg,device=device,fold=fold,fit_n=len(fit),heldout_rows=len(v),multiclass_logloss=float(-np.log(np.clip(observed,1e-7,1)).mean()))
    pd.DataFrame(stats).to_csv(folder/"summary.csv",index=False)
    pd.DataFrame(diag).to_csv(folder/"predictive_quality.csv",index=False)
    save_json(folder/"scored.json",stat)
    print("hurdle",fold,cfg["clock"],cfg["arch"],cfg["shared"],cfg["seed"],round(stats[-1]["mean_daily_delta_per_gate"],5),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=DEST)
    parser.add_argument("--device",default="cuda",choices=["cpu","cuda"])
    parser.add_argument("--clocks",nargs="+",default=["wall","uniform90","activity90"])
    parser.add_argument("--arch",nargs="+",default=["summary","cnn","gru","transformer"])
    parser.add_argument("--seed",nargs="+",type=int,default=[171,719])
    parser.add_argument("--fold",nargs="+",default=list(T.FOLDS))
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    meta,seq=M.read_x(dates,args.root)
    raw=M.read_raw(meta)
    y,known=M.targets(raw,meta.risk.to_numpy())
    for clock in args.clocks:
        data=warped_paths(seq,clock)
        for seed in args.seed:
            for shared in [False,True]:
                for arch in args.arch:
                    cfg=T.model_config(arch,seconds=60 if clock=="wall" else 30,seed=seed,shared=shared,clock=clock,
                        epochs=2 if args.smoke else 30)
                    for fold in args.fold:
                        if (args.root/"stop_development_after_current_fit").exists():
                            print("Training stop requested between complete fits",flush=True)
                            return
                        train_trial(meta,data,y,raw,known,cfg,fold,args.root,args.device)


if __name__=="__main__":
    main()
