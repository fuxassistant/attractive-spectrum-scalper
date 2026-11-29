"""Pre-March, explicitly binary HARD vs TIGHT. Learn advantage in money and its conditional sign.

The policy-weighted log loss has target P*(help | X) = E[gain+ | X]/E[|gain| | X].
Thus combining 2*P*-1 with expected |gain| estimates expected incremental net.
Zero-return differences still train the magnitude, no-effect and adverse-risk heads.
"""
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
from sklearn.metrics import roc_auc_score


TIGHT=ORDERS.index("tight")


class Binary(nn.Module):
    def __init__(self,nchannels,nstatic,cfg):
        super().__init__()
        self.base=M.TemporalNet(nchannels,nstatic,cfg)
        self.predict=nn.Linear(M.N_ARM*M.N_TASK,13)

    def forward(self,x,s):
        return self.predict(self.base(x,s).flatten(1))


def task(y,risk):
    delta=y[:,TIGHT,0]
    return np.column_stack([delta*risk,delta,y[:,TIGHT,1],y[:,TIGHT,2],y[:,TIGHT,3:6],
                            y[:,0,4:6]]).astype("float32")


def fitted_scales(t):
    return dict(abs_mean=np.maximum(np.abs(t[:,:2]).mean(0),.1),
                risk_mu=t[:,2:4].mean(0),risk_sd=np.maximum(t[:,2:4].std(0),.12))


def binary_loss(q,t,s,cfg):
    delta=t[:,0]
    ratio=t[:,:2].abs()/s["abs_mean"]
    gain=(delta>1e-5).float()
    sign_loss=F.binary_cross_entropy_with_logits(q[:,:2],gain[:,None].expand(-1,2),reduction="none")*ratio
    magnitude=(F.softplus(q[:,2:4])-ratio).square()
    event_targets=torch.cat([t[:,4:9],(delta.abs()>1e-5)[:,None],gain[:,None]],1)
    events=F.binary_cross_entropy_with_logits(q[:,6:13],event_targets,reduction="none")
    # The unweighted directional head is defined on changed paths only.
    mask=(delta.abs()>1e-5).float()
    eventloss=events[:,:6].mean(1)+.25*mask*events[:,6]
    risk=((q[:,4:6]-(t[:,2:4]-s["risk_mu"])/s["risk_sd"]).square()).mean(1)
    return .48*sign_loss.mean(1)+.18*magnitude.mean(1)+.12*risk+.22*eventloss


def binary_fit(meta,seq,y,fit,inner,cfg,folder,device):
    M.configure(cfg["seed"],device)
    if device=="cpu":
        torch.set_num_threads(1)
    folder.mkdir(parents=True,exist_ok=True)
    identity=dict(cfg=cfg,source=sha256(Path(__file__)),model_source=sha256(Path(M.__file__)),
        train_dates=sorted(meta.iloc[fit].date.unique()),inner_dates=sorted(meta.iloc[inner].date.unique()),
        train_n=len(fit),inner_n=len(inner))
    if (folder/"fit.json").exists() and json.loads((folder/"fit.json").read_text())!=identity:
        raise ValueError("Changed binary fit identity")
    save_json(folder/"fit.json",identity)
    scale=M.make_scaler(meta,seq,fit,cfg)
    truth=task(y,meta.risk.to_numpy())
    train_y=truth[fit].copy()
    if cfg["shuffle_labels"]:
        f=meta.iloc[fit].reset_index(drop=True)
        rng=np.random.default_rng(cfg["seed"]+661)
        for pos in f.groupby(["date","side","scale_s","target_frac"]).indices.values():
            train_y[pos]=train_y[rng.permutation(pos)]
    props=fitted_scales(train_y)
    np.savez(folder/"scales.npz",**scale,**props)
    pr={k:T.torch_data(v,device) for k,v in props.items()}
    x,s=T.arrays(meta,seq,fit,cfg,scale,device)
    vx,vs=T.arrays(meta,seq,inner,cfg,scale,device)
    ty=T.torch_data(train_y,device)
    vy=T.torch_data(truth[inner],device)
    w=T.torch_data(T.session_weights(meta.iloc[fit].date.to_numpy()),device)
    vw=T.torch_data(T.session_weights(meta.iloc[inner].date.to_numpy()),device)
    model=Binary(x.shape[-1],s.shape[-1],cfg).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=.002)
    hist=[]
    best,stale=1e9,0
    if (folder/"resume.pt").exists():
        d=torch.load(folder/"resume.pt",map_location=device,weights_only=False)
        model.load_state_dict(d["model"])
        optim.load_state_dict(d["optim"])
        hist,best,stale=d["hist"],d["best"],d["stale"]
    if not (folder/"complete.json").exists():
        for epoch in range(len(hist),cfg["epochs"]):
            if stale>=cfg["patience"]:
                break
            begin=time.perf_counter()
            model.train()
            torch.manual_seed(cfg["seed"]+epoch)
            perm=np.random.default_rng(cfg["seed"]*197+epoch).permutation(len(x))
            loss=[]
            for off in range(0,len(x),cfg["batch"]):
                ix=torch.as_tensor(perm[off:off+cfg["batch"]],device=device)
                err=(binary_loss(model(x[ix],s[ix]),ty[ix],pr,cfg)*w[ix]).mean()
                optim.zero_grad(set_to_none=True)
                err.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                optim.step()
                loss.append(err.detach())
            q=T.infer(model,vx,vs)
            v=float((binary_loss(q,vy,pr,cfg)*vw).mean())
            if not np.isfinite(v):
                raise ValueError("Nonfinite binary loss")
            hist.append(dict(epoch=epoch+1,train_loss=float(torch.stack(loss).mean()),validation_loss=v,seconds=time.perf_counter()-begin))
            if v<best-1e-5:
                best,stale=v,0
                T.atomic_torch(model.state_dict(),folder/"model.pt")
            else:
                stale+=1
            T.atomic_torch(dict(model=model.state_dict(),optim=optim.state_dict(),hist=hist,best=best,stale=stale),folder/"resume.pt")
        pd.DataFrame(hist).to_csv(folder/"epochs.csv",index=False)
        save_json(folder/"complete.json",dict(epochs=len(hist),best=best,seconds=sum(i["seconds"] for i in hist)))
    model.load_state_dict(torch.load(folder/"model.pt",map_location=device,weights_only=True))
    return model,scale,props


def predict(meta,seq,rows,cfg,bundle,device):
    model,scale,props=bundle
    q=[]
    for j in range(0,len(rows),2200):
        x,s=T.arrays(meta,seq,rows[j:j+2200],cfg,scale,device)
        q.append(T.infer(model,x,s).cpu().numpy())
    q=np.concatenate(q)
    sig=lambda z:1/(1+np.exp(-np.clip(z,-35,35)))
    pp=sig(q[:,0:2])
    amount=np.logaddexp(0,q[:,2:4])*props["abs_mean"]
    adv=(2*pp-1)*amount
    risk=meta.iloc[rows].risk.to_numpy()
    p=np.zeros((len(q),M.N_ARM,M.N_TASK),np.float32)
    p[:,TIGHT,0]=adv[:,0]/risk
    p[:,TIGHT,1:3]=q[:,4:6]*props["risk_sd"]+props["risk_mu"]
    p[:,TIGHT,3:6]=sig(q[:,6:9])
    p[:,0,4:6]=sig(q[:,9:11])
    diagnostics=pd.DataFrame(dict(usd_weighted_p=pp[:,0],r_weighted_p=pp[:,1],
        abs_delta_usd=amount[:,0],delta_usd=adv[:,0],delta_r=adv[:,1],prob_change=sig(q[:,11]),
        prob_help_if_changed=sig(q[:,12]),prob_tail=p[:,TIGHT,3]))
    return p,diagnostics


def trial(meta,seq,raw,y,known,cfg,fold,root,device):
    folder=root/"binary_cv"/(cfg["arch"]+"-"+M.signature(cfg))/fold
    if (folder/"scored.json").exists():
        return
    fit,inner,val=T.split_indices(meta,known,*T.FOLDS[fold],cfg["subset"])
    model=binary_fit(meta,seq,y,fit,inner,cfg,folder,device)
    p,diag=predict(meta,seq,val,cfg,model,device)
    v=meta.iloc[val].reset_index(drop=True)
    prior=T.fit_prior(meta,raw,y,fit)
    stats,_,actions=T.metrics(v,raw[val],p,y[val],known[val],prior)
    frame=v[M.KEY+["gate_ns"]].copy()
    for name,arm in actions.items():
        frame["arm_"+name]=arm
        frame["delta_"+name]=raw[val,arm,0]-raw[val,0,0]
    frame.to_parquet(folder/"blocked_decisions.parquet",index=False)
    diag=pd.concat([v[M.KEY+["gate_ns"]],diag],axis=1)
    diag.to_parquet(folder/"blocked_advantage.parquet",index=False)
    true=(raw[val,TIGHT,0]-raw[val,0,0]).astype(float)
    ok=np.isfinite(true)
    changed=ok&(np.abs(true)>1e-5)
    pred=diag.loc[changed,"usd_weighted_p"].to_numpy()
    wt=np.abs(true[changed])
    brier=np.average((pred-(true[changed]>0))**2,weights=wt)
    auc=roc_auc_score(true[changed]>0,diag.loc[changed,"prob_help_if_changed"])
    bins=pd.qcut(diag.loc[ok,"usd_weighted_p"],10,labels=False,duplicates="drop")
    cal=diag.loc[ok,["date","usd_weighted_p","delta_usd","prob_tail"]].copy()
    cal["decile"]=bins
    cal["real_delta"]=true[ok]
    cal["real_tail"]=true[ok]<-.25*v.risk.to_numpy()[ok]
    cal.groupby("decile").agg(n=("date","size"),dates=("date","nunique"),predicted_delta=("delta_usd","mean"),real_delta=("real_delta","mean"),predicted_tail=("prob_tail","mean"),real_tail=("real_tail","mean")).to_csv(folder/"calibration.csv")
    pd.DataFrame(stats).to_csv(folder/"summary.csv",index=False)
    save_json(folder/"scored.json",dict(cfg=cfg,fold=fold,train_n=len(fit),validation_n=len(val),
        pair_known=int(ok.sum()),changed=int(changed.sum()),weighted_brier=brier,conditional_sign_auc=auc))
    print("binary",fold,cfg["arch"],cfg["mode"],cfg["seed"],"guard",round(stats[-1]["mean_daily_delta_per_gate"],4),"auc",round(auc,3),flush=True)


def configurations(phase):
    if phase=="core":
        return [T.model_config(a,seed=s,objective="usd_binary") for s in [171,719,1381] for a in ["summary","cnn","gru","transformer"]]
    if phase=="control":
        return [T.model_config(a,mode=m,objective="usd_binary",**extra) for a in ["summary","cnn","gru","transformer"]
                for m,extra in [("price",{}),("flow",{}),("joint",{"shuffle_labels":True}),("joint",{"shuffle_order":True})]
                if a!="summary" or not extra.get("shuffle_order")]
    raise ValueError(phase)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",nargs="+",choices=["core","control"],default=["core"])
    parser.add_argument("--root",type=Path,default=DEST)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--fold",nargs="+",default=list(T.FOLDS))
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    meta,seq=M.read_x(dates,a.root)
    raw=M.read_raw(meta)
    y,known=M.targets(raw,meta.risk.to_numpy())
    for phase in a.profile:
        for cfg in configurations(phase):
            for fold in a.fold:
                trial(meta,seq,raw,y,known,dict(cfg,epochs=2) if a.smoke else cfg,fold,a.root,a.device)
                if a.smoke:
                    return


if __name__=="__main__":
    main()
