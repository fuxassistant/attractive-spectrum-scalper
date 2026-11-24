"""Compare hindsight one-hot labels, equally winning sets, near-winning sets and monetary regret.

Only the static reachability mask enters the decision input. Future exit classes, returns, winning
sets and payoff gaps are labels. This post-discovery pre-March comparison is outside final selection.
"""
import argparse
import json
from pathlib import Path
import time

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_feasibility as E
from .profit_sequence_teacher_labels import bits
from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,save_json
from experiments.amplitude_oracle_v1.run import sha256
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F


OBJECTIVES=["onehot_exact","set_exact","set_near","cash_near"]


def array_targets(raw,risk,feasible):
    net=raw[:,:,0].astype(float)
    attainable=np.where(feasible,net,-np.inf)
    peak=np.max(attainable,axis=1)
    best=feasible&(np.abs(net-peak[:,None])<1e-6)
    near=feasible&(net>=peak[:,None]-.10*risk[:,None]-1e-6)
    regret=peak[:,None]-net
    return best,near,regret.astype("float32")


def tensors(targets,ix,device):
    return tuple(T.torch_data(v[ix],device) for v in targets)


def loss(logits,ys,objective,scale):
    can,best,near,regret=ys
    logp=F.log_softmax(logits.masked_fill(~can,-1e8),dim=1)
    p=logp.exp()
    count=(can.sum(1)-1).clamp_min(1)
    prior=can.float()*.5/count[:,None]
    prior[:,0]=torch.where(can.sum(1)==1,1.,.5)
    kl=(p*(logp-torch.log(prior.clamp_min(1e-10)))).sum(1)
    if objective=="onehot_exact":
        label=best.int().argmax(1)
        return -logp.gather(1,label[:,None]).squeeze(1)+.02*kl
    valid=best if objective=="set_exact" else near
    multiple=-torch.logsumexp(logp.masked_fill(~valid,-1e8),dim=1)
    if objective=="cash_near":
        return .75*(p*regret/scale).sum(1)+.25*multiple+.02*kl
    return multiple+.02*kl


def fit(meta,seq,targets,fit_idx,inner_idx,cfg,folder,device):
    M.configure(cfg["seed"],device)
    if device=="cpu":torch.set_num_threads(1)
    folder.mkdir(exist_ok=True,parents=True)
    receipt=dict(cfg=cfg,device=device,train_dates=sorted(meta.iloc[fit_idx].date.unique()),
        inner_dates=sorted(meta.iloc[inner_idx].date.unique()),fit_n=len(fit_idx),inner_n=len(inner_idx),source_sha=sha256(Path(__file__)))
    if (folder/"fit.json").is_file() and json.loads((folder/"fit.json").read_text())!=receipt:
        raise ValueError("Different teacher fit")
    save_json(folder/"fit.json",receipt)
    scale=M.make_scaler(meta,seq,fit_idx,cfg)
    np.savez(folder/"scales.npz",**scale)
    a,s=T.arrays(meta,seq,fit_idx,cfg,scale,device)
    x,z=T.arrays(meta,seq,inner_idx,cfg,scale,device)
    yf=tensors(targets,fit_idx,device)
    yi=tensors(targets,inner_idx,device)
    reg=targets[-1][fit_idx]
    cash_scale=max(.1,float(np.mean(reg[targets[0][fit_idx]])))
    w=T.torch_data(T.session_weights(meta.iloc[fit_idx].date.to_numpy()),device)
    wi=T.torch_data(T.session_weights(meta.iloc[inner_idx].date.to_numpy()),device)
    net=M.TemporalNet(a.shape[-1],s.shape[-1],cfg).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.002)
    hist=[]
    best,patience=1e9,0
    if (folder/"resume.pt").exists():
        e=torch.load(folder/"resume.pt",map_location=device,weights_only=False)
        net.load_state_dict(e["net"])
        opt.load_state_dict(e["opt"])
        hist,best,patience=e["hist"],e["best"],e["patience"]
    if not (folder/"complete.json").exists():
      for epoch in range(len(hist),cfg["epochs"]):
        if patience>=cfg["patience"]:break
        begin=time.perf_counter()
        net.train()
        torch.manual_seed(cfg["seed"]+epoch)
        perm=np.random.default_rng(cfg["seed"]*131+epoch).permutation(len(a))
        train=[]
        for j in range(0,len(a),cfg["batch"]):
            ix=torch.as_tensor(perm[j:j+cfg["batch"]],device=device)
            l=loss(net(a[ix],s[ix])[:,:,0],tuple(t[ix] for t in yf),cfg["objective"],cash_scale)
            value=(l*w[ix]).mean()
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            train.append(value.detach())
        pred=T.infer(net,x,z)[:,:,0]
        err=float((loss(pred,yi,cfg["objective"],cash_scale)*wi).mean())
        if not np.isfinite(err):raise ValueError("Nonfinite set-teacher loss")
        hist.append(dict(epoch=epoch+1,train=float(torch.stack(train).mean()),inner=err,seconds=time.perf_counter()-begin))
        if err<best-1e-5:
            best,patience=err,0
            T.atomic_torch(net.state_dict(),folder/"model.pt")
        else:patience+=1
        T.atomic_torch(dict(net=net.state_dict(),opt=opt.state_dict(),hist=hist,best=best,patience=patience),folder/"resume.pt")
      save_json(folder/"complete.json",dict(epochs=len(hist),best=best,cash_scale=cash_scale,seconds=sum(h["seconds"] for h in hist)))
      pd.DataFrame(hist).to_csv(folder/"epochs.csv",index=False)
    net.load_state_dict(torch.load(folder/"model.pt",map_location=device,weights_only=True))
    return net,scale


def trial(m,s,raw,y,known,targets,cfg,fold,root,device):
    folder=root/"set_teacher_cv"/(cfg["arch"]+"-"+M.signature(cfg))/fold
    if (folder/"scored.json").exists():return
    fit_idx,inner,val=T.split_indices(m,known,*T.FOLDS[fold],1)
    net,scale=fit(m,s,targets,fit_idx,inner,cfg,folder,device)
    parts=[]
    for j in range(0,len(val),1900):
        x,z=T.arrays(m,s,val[j:j+1900],cfg,scale,device)
        parts.append(T.infer(net,x,z)[:,:,0].cpu().numpy())
    logits=np.where(targets[0][val],np.concatenate(parts),-1e8)
    arm=np.round(logits,8).argmax(1)
    v=m.iloc[val][KEY+["gate_ns"]].reset_index(drop=True)
    v["arm"]=arm
    v.to_parquet(folder/"oof_actions.parquet",index=False)
    ii=np.arange(len(val))
    exact,near=targets[1][val],targets[2][val]
    rows=[]
    for role,a in [("model",arm),("hard",np.zeros(len(arm),int)),("always_tight",np.full(len(arm),ORDERS.index("tight")))]:
        # All comparison measures use full menu support, to keep grade and economic metrics comparable.
        valid=known[val]
        money=raw[val,a,0]
        d=money-raw[val,0,0]
        q=pd.DataFrame(dict(date=v.date,delta=d,selected=a!=0,hit=exact[ii,a],near_hit=near[ii,a],
            regret=targets[3][val,a],strict=y[val,a,4],favorable=y[val,a,5],mae=raw[val,a,1]-raw[val,0,1]))
        dd=q[valid].groupby("date").mean()
        rr=dict(role=role,known=int(valid.sum()),all_gates=len(v),sessions=len(dd),oracle_opportunity_share=np.mean(~exact[valid,0]),
            exact_hit_on_improvable=q.loc[valid&~exact[:,0],"hit"].mean(),exact_hit_on_hard_optimal=q.loc[valid&exact[:,0],"hit"].mean(),
            known_total_delta=q.loc[valid,"delta"].sum(),**{k+"_session_mean":vv for k,vv in dd.mean().to_dict().items()})
        rows.append(rr)
        if role=="model":dd.to_csv(folder/"model_daily.csv")
    pd.DataFrame(rows).to_csv(folder/"metrics.csv",index=False)
    save_json(folder/"scored.json",dict(cfg=cfg,fold=fold,device=device,train_n=len(fit_idx),heldout_gates=len(v)))
    print("set_teacher",fold,cfg["arch"],cfg["objective"],cfg["seed"],round(rows[0]["delta_session_mean"],4),flush=True)


def run(root,seeds,archs,objectives,device):
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    m,s=M.read_x(dates,root)
    raw=M.read_raw(m)
    y,known=M.targets(raw,m.risk.to_numpy())
    could,_=E.masks(E.inputs(m))
    best,near,reg=array_targets(raw,m.risk.to_numpy(),could)
    # Use the double-precision teacher for ties; float32 targets are only used for the money loss.
    lab=pd.read_parquet(root/"development_teacher_targets"/"teacher_only.parquet",columns=KEY+[
        "teacher_all_known","teacher_best_feasible_mask","teacher_near_010r_feasible_mask","structurally_possible_mask"])
    if not lab[KEY].equals(m[KEY]) or not np.array_equal(known,lab.teacher_all_known.to_numpy()):
        raise ValueError("Teacher labels and observations mismatched")
    if not np.array_equal(bits(could),lab.structurally_possible_mask.to_numpy()):
        raise ValueError("Static mask disagrees with teacher packet")
    shifts=np.arange(len(ORDERS))
    best=(lab.teacher_best_feasible_mask.to_numpy()[:,None]&(1<<shifts))!=0
    near=(lab.teacher_near_010r_feasible_mask.to_numpy()[:,None]&(1<<shifts))!=0
    targets=(could,best,near,reg)
    for seed in seeds:
        for arch in archs:
            for obj in objectives:
                cfg=T.model_config(arch,seed=seed,objective=obj,epochs=24,patience=4)
                for fold in T.FOLDS:
                    if (root/"stop_cpu_diagnostics_after_current_fit").exists():return
                    trial(m,s,raw,y,known,targets,cfg,fold,root,device)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--seeds",nargs="+",type=int,default=[171,719,1381])
    p.add_argument("--arch",nargs="+",default=["summary","cnn"])
    p.add_argument("--objectives",nargs="+",default=OBJECTIVES)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    run(a.root,a.seeds,a.arch,a.objectives,a.device)
