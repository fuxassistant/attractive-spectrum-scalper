"""A full-information pairwise teacher on each feasible comparison, weighted by observed economic difference."""
import argparse
import json
from pathlib import Path
import time

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_feasibility as E
from .profit_sequence_data import DEST,SOURCE,ORDERS,KEY,save_json
from experiments.amplitude_oracle_v1.run import sha256
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F


def pair_targets(net,possible):
    a,b=np.triu_indices(len(ORDERS),k=1)
    delta=net[:,a]-net[:,b]
    valid=possible[:,a]&possible[:,b]&np.isfinite(delta)&(np.abs(delta)>1e-6)
    return np.where(valid,np.sign(delta),0).astype("float32"),np.where(valid,np.abs(delta),0).astype("float32"),a,b


def rank_loss(scores,sign,weight,a,b):
    diff=scores[:,a]-scores[:,b]
    # Two outcomes with identical money contribute no arbitrary preference.
    terms=F.softplus(-sign*diff)*weight
    penalty=(scores-scores[:,[0]]).square().mean(1)
    return terms.mean(1)+.002*penalty


def train(meta,seq,sign,amount,a,b,fit,inner,cfg,folder):
    M.configure(cfg["seed"],"cpu")
    torch.set_num_threads(1)
    folder.mkdir(exist_ok=True,parents=True)
    identity=dict(cfg=cfg,device="cpu",source=sha256(Path(__file__)),fit_dates=sorted(meta.iloc[fit].date.unique()),inner_dates=sorted(meta.iloc[inner].date.unique()))
    if (folder/"fit.json").exists() and json.loads((folder/"fit.json").read_text())!=identity:raise ValueError("Rank identity mismatch")
    save_json(folder/"fit.json",identity)
    sc=M.make_scaler(meta,seq,fit,cfg)
    np.savez(folder/"scales.npz",**sc)
    x,s=T.arrays(meta,seq,fit,cfg,sc,"cpu")
    vx,vs=T.arrays(meta,seq,inner,cfg,sc,"cpu")
    w=np.abs(sign) if cfg["objective"]=="pair_sign" else amount
    normalization=max(.01,float(w[fit].mean()))
    weight=T.torch_data(w[fit]/normalization,"cpu")
    vw=T.torch_data(w[inner]/normalization,"cpu")
    sy=T.torch_data(sign[fit],"cpu")
    vsy=T.torch_data(sign[inner],"cpu")
    d=T.torch_data(T.session_weights(meta.iloc[fit].date.to_numpy()),"cpu")
    vd=T.torch_data(T.session_weights(meta.iloc[inner].date.to_numpy()),"cpu")
    net=M.TemporalNet(x.shape[-1],s.shape[-1],cfg)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.002)
    history=[]
    best,stale=1e9,0
    if (folder/"resume.pt").is_file():
        ck=torch.load(folder/"resume.pt",weights_only=False)
        history,best,stale=ck["history"],ck["best"],ck["stale"]
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["optimizer"])
    if not (folder/"complete.json").is_file():
      for ep in range(len(history),cfg["epochs"]):
        if stale>=cfg["patience"]:break
        begin=time.perf_counter()
        net.train()
        torch.manual_seed(cfg["seed"]+ep)
        perm=np.random.default_rng(cfg["seed"]*177+ep).permutation(len(x))
        losses=[]
        for j in range(0,len(x),cfg["batch"]):
            idx=torch.as_tensor(perm[j:j+cfg["batch"]])
            loss=(rank_loss(net(x[idx],s[idx])[:,:,0],sy[idx],weight[idx],a,b)*d[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            losses.append(loss.detach())
        err=float((rank_loss(T.infer(net,vx,vs)[:,:,0],vsy,vw,a,b)*vd).mean())
        if not np.isfinite(err):raise ValueError("Nonfinite ranking loss")
        history.append(dict(epoch=ep+1,train=float(torch.stack(losses).mean()),inner=err,seconds=time.perf_counter()-begin))
        if err<best-1e-5:
            best,stale=err,0
            T.atomic_torch(net.state_dict(),folder/"model.pt")
        else:stale+=1
        T.atomic_torch(dict(history=history,best=best,stale=stale,net=net.state_dict(),optimizer=opt.state_dict()),folder/"resume.pt")
      pd.DataFrame(history).to_csv(folder/"epochs.csv",index=False)
      save_json(folder/"complete.json",dict(epochs=len(history),seconds=sum(i["seconds"] for i in history),weight_normalizer=normalization))
    net.load_state_dict(torch.load(folder/"model.pt",weights_only=True))
    return net,sc


def evaluate(m,x,raw,y,known,possible,sign,amount,a,b,cfg,fold,root):
    folder=root/"pair_rank_cv"/(cfg["arch"]+"-"+M.signature(cfg))/fold
    if (folder/"scored.json").is_file():return
    fit,inner,val=T.split_indices(m,known,*T.FOLDS[fold],1)
    net,sc=train(m,x,sign,amount,a,b,fit,inner,cfg,folder)
    preds=[]
    for i in range(0,len(val),1800):
        xx,ss=T.arrays(m,x,val[i:i+1800],cfg,sc,"cpu")
        preds.append(T.infer(net,xx,ss)[:,:,0].numpy())
    scores=np.where(possible[val],np.concatenate(preds),-1e9)
    chosen=np.round(scores,8).argmax(1)
    v=m.iloc[val][KEY+["gate_ns"]].reset_index(drop=True)
    v["arm"]=chosen
    v.to_parquet(folder/"oof_actions.parquet",index=False)
    best=np.max(raw[val,:,0],axis=1)
    good=known[val]
    rows=[]
    for role,arm in [("model",chosen),("hard",np.zeros(len(val),int)),("always_tight",np.full(len(val),ORDERS.index("tight")))]:
        cash=raw[val,arm,0]
        regret=best-cash
        delta=cash-raw[val,0,0]
        z=pd.DataFrame(dict(date=v.date,delta=delta,selected=arm!=0,hit=regret<1e-6,near_hit=regret<=m.iloc[val].risk.to_numpy()*.1+1e-6,
            regret=regret,strict=y[val,arm,4],favorable=y[val,arm,5],mae=raw[val,arm,1]-raw[val,0,1]))
        day=z[good].groupby("date").mean()
        opportunity=best>raw[val,0,0]+1e-6
        rows.append(dict(role=role,known=int(good.sum()),all_gates=len(v),sessions=len(day),oracle_opportunity_share=opportunity[good].mean(),
            exact_hit_on_improvable=z.loc[good&opportunity,"hit"].mean(),exact_hit_on_hard_optimal=z.loc[good&~opportunity,"hit"].mean(),
            known_total_delta=z.loc[good,"delta"].sum(),**{k+"_session_mean":val_ for k,val_ in day.mean().to_dict().items()}))
        if role=="model":day.to_csv(folder/"model_daily.csv")
    pd.DataFrame(rows).to_csv(folder/"metrics.csv",index=False)
    save_json(folder/"scored.json",dict(cfg=cfg,fold=fold,train_n=len(fit),device="cpu",heldout_gates=len(v)))
    print("pair_rank",cfg["arch"],cfg["objective"],cfg["seed"],fold,round(rows[0]["delta_session_mean"],5),flush=True)


def run(root,seeds,arches):
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    m,x=M.read_x(dates,root)
    raw=M.read_raw(m)
    y,known=M.targets(raw,m.risk.to_numpy())
    possible=E.masks(E.inputs(m))[0]
    sign,amount,a,b=pair_targets(raw[:,:,0],possible)
    # The actual objective gradients must point opposite ways for rare +4 and two -1 interventions.
    fake=np.zeros((3,len(ORDERS)),np.float32)
    intervention=ORDERS.index("tight")
    fake[:,intervention]=[4.,-1.,-1.]
    can=np.zeros_like(fake,bool)
    can[:,[0,intervention]]=True
    sg,mag,aa,bb=pair_targets(fake,can)
    probes={}
    for mode,w in [("sign",np.abs(sg)),("cash",mag)]:
        logits=torch.zeros(fake.shape,requires_grad=True)
        rank_loss(logits,torch.tensor(sg),torch.tensor(w),aa,bb).mean().backward()
        probes[mode]=float(logits.grad[:,intervention].sum())
    if not probes["cash"]<0<probes["sign"]:raise AssertionError("Ranking objective failed payout/sign counterexample")
    diag=root/"pair_rank_cv"
    diag.mkdir(exist_ok=True)
    save_json(diag/"payoff_gradient_control.json",dict(payouts=[4,-1,-1],hit_rate=1/3,mean_cash=2/3,logit_gradients=probes))
    for seed in seeds:
        for objective in ["pair_cash","pair_sign"]:
            for arch in arches:
                cfg=T.model_config(arch,seed=seed,objective=objective,epochs=24,patience=4)
                for fold in T.FOLDS:
                    if (root/"stop_cpu_diagnostics_after_current_fit").exists():return
                    evaluate(m,x,raw,y,known,possible,sign,amount,a,b,cfg,fold,root)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--seeds",nargs="+",type=int,default=[171,719,1381])
    p.add_argument("--arch",nargs="+",default=["summary","cnn"])
    args=p.parse_args()
    run(args.root,args.seeds,args.arch)
