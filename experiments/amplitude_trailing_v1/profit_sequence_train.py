"""Blocked development training; this command does not open March or April outcome columns."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from . import profit_sequence_model as M
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.amplitude_oracle_v1.run import sha256
from .profit_sequence_data import DEST,SOURCE,ORDERS,save_json


PROTOCOL=Path(__file__).parent/"profit_sequence_protocol.json"
FOLDS={name:(a,b) for name,a,b in json.loads(PROTOCOL.read_text())["folds"]}
SCHEMA="seqtrain-1"


def model_config(arch,mode="joint",seconds=60,seed=171,**extra):
    config = dict(arch=arch,mode=mode,seconds=seconds,seed=seed,hidden=32,epochs=30,patience=5,
        lr=.0012,batch=192,subset=1,shuffle_order=False,shuffle_labels=False,criterion="direct",
    )
    return config | extra


def session_weights(dates):
    u,c=np.unique(dates,return_counts=True)
    counts=pd.Series(c,index=u)
    w=1/counts.reindex(dates).to_numpy()
    return (w/w.mean()).astype("float32")


def torch_data(x,device):
    return torch.as_tensor(np.ascontiguousarray(x),device=device)


def arrays(meta,seq,idx,cfg,scale,device):
    x,s=M.transform(meta,seq,idx,cfg,scale)
    return torch_data(x,device),torch_data(s,device)


def targets_scaled(y,scale):
    out=y.copy()
    out[:,:,:3]=(out[:,:,:3]-scale["ym"])/scale["ys"]
    return out


def loss_per_row(pred,y,criterion):
    diff=(pred[:,:,0:3]-y[:,:,0:3])
    if criterion=="robust":
        reg=F.smooth_l1_loss(pred[:,:,0:3],y[:,:,0:3],reduction="none",beta=1)
    else:
        reg=diff.square()
    # Hard delta is zero by definition, so only the active arms need a regression gradient.
    reg=reg[:,1:,:].mean(1)
    event=F.binary_cross_entropy_with_logits(pred[:,:,3:],y[:,:,3:],reduction="none").mean(1)
    return .58*reg[:,0]+.12*reg[:,1]+.06*reg[:,2]+.10*event[:,0]+.07*event[:,1]+.07*event[:,2]


@torch.no_grad()
def infer(model,x,s,batch=512):
    model.eval()
    outputs=[model(x[j:j+batch],s[j:j+batch]) for j in range(0,len(x),batch)]
    return torch.cat(outputs,dim=0)


def atomic_torch(obj,dest):
    tmp=dest.with_suffix(".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,dest)


def nbytes_weights(model):
    return sum(p.numel() for p in model.parameters())


def fit(meta,seq,y,fit_idx,tune_idx,cfg,folder,device="cuda"):
    M.configure(cfg["seed"],device)
    modelpath=folder/"model.pt"
    source=Path(__file__).parent
    identity=dict(cfg=cfg,fit_dates=sorted(meta.iloc[fit_idx].date.unique()),
        inner_dates=sorted(meta.iloc[tune_idx].date.unique()),fit_n=len(fit_idx),inner_n=len(tune_idx),
        model_sha=sha256(source/"profit_sequence_model.py"),training_schema=SCHEMA,
        protocol_sha=sha256(PROTOCOL),x_schema_sha=sha256(source/"profit_sequence_data.py"))
    folder.mkdir(parents=True,exist_ok=True)
    fitmeta=folder/"fit.json"
    if fitmeta.exists() and json.loads(fitmeta.read_text())!=identity:
        raise ValueError("Refusing to reuse different fit identity in "+str(folder))
    if not fitmeta.exists():
        save_json(fitmeta,identity)
    scale=M.make_scaler(meta,seq,fit_idx,cfg)
    yfit=y[fit_idx].copy()
    if cfg["shuffle_labels"]:
        f=meta.iloc[fit_idx].reset_index(drop=True)
        rng=np.random.default_rng(cfg["seed"]+660)
        for pos in f.groupby(["date","side","target_frac","scale_s"]).indices.values():
            yfit[pos]=yfit[rng.permutation(pos)]
    scale["ym"]=yfit[:,:,:3].mean(axis=0,dtype="float64").astype("float32")
    scale["ys"]=np.maximum(yfit[:,:,:3].std(axis=0,dtype="float64"),.12).astype("float32")
    np.savez(folder/"scale.npz",**scale)
    x,st=arrays(meta,seq,fit_idx,cfg,scale,device)
    xt,stt=arrays(meta,seq,tune_idx,cfg,scale,device)
    yt=torch_data(targets_scaled(yfit,scale),device)
    vy=torch_data(targets_scaled(y[tune_idx],scale),device)
    weights=torch_data(session_weights(meta.iloc[fit_idx].date.to_numpy()),device)
    vweights=torch_data(session_weights(meta.iloc[tune_idx].date.to_numpy()),device)
    model=M.TemporalNet(x.shape[-1],st.shape[-1],cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=.002)
    start,best,stale,history=0,float("inf"),0,[]
    resume=folder/"resume.pt"
    if resume.exists():
        record=torch.load(resume,map_location=device,weights_only=False)
        model.load_state_dict(record["weights"])
        optimizer.load_state_dict(record["optimizer"])
        start,best,stale,history=record["epoch"]+1,record["best"],record["stale"],record["history"]
    if not (folder/"complete.json").exists():
        for epoch in range(start,cfg["epochs"]):
            if stale>=cfg["patience"]:
                break
            tick=time.perf_counter()
            model.train()
            torch.manual_seed(cfg["seed"]+epoch)
            rng=np.random.default_rng(cfg["seed"]*103+epoch)
            perm=rng.permutation(len(x))
            losses=[]
            for offset in range(0,len(x),cfg["batch"]):
                ix=torch.as_tensor(perm[offset:offset+cfg["batch"]],device=device)
                out=model(x[ix],st[ix])
                losses_row=loss_per_row(out,yt[ix],cfg["criterion"])
                value=(losses_row*weights[ix]).mean()
                optimizer.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                optimizer.step()
                losses.append(value.detach())
            pout=infer(model,xt,stt)
            val=float((loss_per_row(pout,vy,cfg["criterion"])*vweights).mean())
            if not np.isfinite(val):
                raise ValueError("Nonfinite inner validation loss")
            history.append(dict(epoch=epoch+1,train_loss=float(torch.stack(losses).mean()),
                                inner_loss=val,seconds=time.perf_counter()-tick))
            if val < best-1e-5:
                best,stale=val,0
                atomic_torch(model.state_dict(),modelpath)
            else:
                stale+=1
            atomic_torch(dict(epoch=epoch,best=best,stale=stale,history=history,
                              weights=model.state_dict(),optimizer=optimizer.state_dict()),resume)
        pd.DataFrame(history).to_csv(folder/"epochs.csv",index=False)
        save_json(folder/"complete.json",dict(params=nbytes_weights(model),best_loss=best,
            best_epoch=int(np.argmin([v["inner_loss"] for v in history]))+1,epochs=len(history),
            seconds=sum(v["seconds"] for v in history),model_sha=sha256(modelpath)))
    model.load_state_dict(torch.load(modelpath,map_location=device,weights_only=True))
    return model,scale


def predict(meta,seq,idx,cfg,model,scale,device):
    pieces=[]
    for start in range(0,len(idx),3000):
        x,s=arrays(meta,seq,idx[start:start+3000],cfg,scale,device)
        pieces.append(infer(model,x,s).cpu().numpy())
    return M.prediction(np.concatenate(pieces),scale)


def metrics(m,raw,p,y,known,prior):
    rows=[]
    base=raw[:,0,0]
    r=m.risk.to_numpy()
    d=m.date.to_numpy()
    selected={}
    for kind in ["hard","tight","fixed_train","net","guard"]:
        if kind=="hard":
            arm=np.zeros(len(m),dtype=int)
        elif kind=="tight":
            arm=np.full(len(m),ORDERS.index("tight"))
        elif kind=="fixed_train":
            arm=np.full(len(m),prior["fixed"])
        else:
            arm=M.pick(p,r,kind)
        selected[kind]=arm
        chosen=raw[np.arange(len(raw)),arm]
        ok=np.isfinite(chosen[:,0]) & np.isfinite(base)
        part=chosen[ok]
        delta=part[:,0]-base[ok]
        sub=pd.DataFrame({"date":d[ok],"delta":delta})
        rows.append(dict(rule=kind,days=len(np.unique(d)),all_gate_rows=len(m),known_pairs=int(ok.sum()),
            unknown_pairs=int((~ok).sum()),nonhard=int((arm!=0).sum()),net_delta_sum=float(delta.sum()),
            net_delta_mean=float(delta.mean()),mean_daily_delta_per_gate=float(sub.groupby("date").delta.mean().mean()),
            dd_delta_mean=float((part[:,2]-raw[ok,0,2]).mean()),mae_delta_mean=float((part[:,1]-raw[ok,0,1]).mean()),
            chosen_net_p05=float(np.quantile(part[:,0],.05)),hard_net_p05=float(np.quantile(base[ok],.05))))
    diagnostics=[]
    for j,k in enumerate(M.REGRESSION+M.EVENTS):
        error=(p[known,:,j]-y[known,:,j])**2
        priorerr=(prior["y"][:,j]-y[known,:,j])**2
        diagnostics.append(dict(target=k,n=int(known.sum()),error=float(error.mean()),
                    prior_error=float(priorerr.mean()),gain=float(priorerr.mean()-error.mean())))
    return rows,diagnostics,selected


def split_indices(meta,known,a,b,subset):
    prior_dates=sorted(d for d in meta.date.unique() if d<a)
    n_inner=max(5,min(12,len(prior_dates)//5))
    inner_dates=prior_dates[-n_inner:]
    dates=prior_dates[:-n_inner]
    keep=set(dates[::subset])
    fit=np.flatnonzero(meta.date.isin(keep).to_numpy()&known)
    tune=np.flatnonzero(meta.date.isin(inner_dates).to_numpy()&known)
    val=np.flatnonzero(meta.date.ge(a).to_numpy()&meta.date.lt(b).to_numpy())
    return fit,tune,val


def fit_prior(meta,raw,y,fit):
    w=session_weights(meta.iloc[fit].date.to_numpy())
    by_net=np.average(raw[fit,:,0]-raw[fit,0:1,0],weights=w,axis=0)
    return dict(fixed=int(by_net.argmax()),y=np.average(y[fit],weights=w,axis=0))


def trial(meta,seq,raw,y,known,cfg,fold,root,device):
    a,b=FOLDS[fold]
    six,ine,val=split_indices(meta,known,a,b,cfg["subset"])
    folder=root/"cv"/(cfg["arch"]+"-"+M.signature(cfg))/fold
    if (folder/"scored.json").exists():
        return False
    model,scale=fit(meta,seq,y,six,ine,cfg,folder,device)
    p=predict(meta,seq,val,cfg,model,scale,device)
    v=meta.iloc[val].reset_index(drop=True)
    prior=fit_prior(meta,raw,y,six)
    stats,diag,selected=metrics(v,raw[val],p,y[val],known[val],prior)
    frame=v[M.KEY+["gate_ns"]].copy()
    for rule,arms in selected.items():
        frame["arm_"+rule]=arms
        frame["delta_"+rule]=raw[val,arms,0]-raw[val,0,0]
    frame.to_parquet(folder/"blocked_decisions.parquet",index=False)
    pd.DataFrame(stats).to_csv(folder/"summary.csv",index=False)
    pd.DataFrame(diag).to_csv(folder/"predictive_quality.csv",index=False)
    save_json(folder/"scored.json",dict(cfg=cfg,fold=fold,fit_n=len(six),inner_n=len(ine),
        heldout_rows=len(val),heldout_days=v.date.nunique(),heldout_complete=int(known[val].sum()),fixed_arm=prior["fixed"]))
    print(fold,cfg["arch"],cfg["mode"],cfg["seconds"],cfg["seed"],"subset",cfg["subset"],
          "epochs",json.loads((folder/"complete.json").read_text())["epochs"],
          "guard",round(stats[-1]["mean_daily_delta_per_gate"],5),flush=True)
    del model
    if device=="cuda":
        torch.cuda.empty_cache()
    return True


def suite(profile):
    cfg=model_config
    if profile=="smoke":
        return [cfg("cnn",epochs=2,patience=1)],["dec"]
    if profile=="core":
        return [cfg(arch) for arch in ["summary","cnn","gru","transformer"]],list(FOLDS)
    if profile=="ablation":
        trials=[cfg(arch,mode=mode) for arch in ["summary","cnn","gru","transformer"] for mode in ["price","flow"]]
        trials += [cfg(arch,shuffle_order=True) for arch in ["cnn","gru","transformer"]]
        trials += [cfg(arch,shuffle_labels=True) for arch in ["summary","cnn","gru"]]
        return trials,list(FOLDS)
    if profile=="replication":
        return [cfg(arch,seed=seed) for seed in [719,1381] for arch in ["summary","cnn","gru","transformer"]],list(FOLDS)
    if profile=="duration":
        return [cfg(arch,seconds=secs) for secs in [30,90] for arch in ["summary","cnn","gru","transformer"]],list(FOLDS)
    if profile=="curve":
        return [cfg(arch,subset=subset) for subset in [4,2] for arch in ["summary","cnn","gru","transformer"]],list(FOLDS)
    if profile=="robust":
        return [cfg(arch,criterion="robust") for arch in ["summary","cnn","gru","transformer"]],list(FOLDS)
    raise ValueError(profile)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",nargs="+",choices=["smoke","core","ablation","replication","duration","curve","robust"],required=True)
    parser.add_argument("--fold",choices=list(FOLDS))
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--root",type=Path,default=DEST)
    args=parser.parse_args()
    days=sorted(p.name for p in (args.root/"tapes").iterdir() if p.name[:2]=="20" and p.name<"2026-03-01" and (p/"receipt.json").is_file())
    expected=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    if days!=expected:
        raise RuntimeError("Pre-March sequence checkpoints not all present")
    meta,seq=M.read_x(days,args.root)
    raw=M.read_raw(meta)
    y,known=M.targets(raw,meta.risk.to_numpy())
    print("Chronological development gate data",len(meta),len(days),seq.shape,"device",args.device,flush=True)
    count=0
    for profile in args.profile:
        configs,folds=suite(profile)
        for cfg in configs:
            for fold in ([args.fold] if args.fold else folds):
                if trial(meta,seq,raw,y,known,cfg,fold,args.root,args.device):
                    count+=1
                if args.limit and count>=args.limit:
                    return


if __name__=="__main__":
    main()
