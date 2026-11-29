"""Weekly LSTM with a physical Renko clock and optional executable-equity area objective."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"
VARIANTS={
    "minute_hard":dict(bricks=False,penalty=0.),
    "dual_hard":dict(bricks=True,penalty=0.),
    "dual_area15":dict(bricks=True,penalty=1.5),
    "dual_area20":dict(bricks=True,penalty=2.),
    "dual_area15_nobreak":dict(bricks=True,penalty=1.5,no_break=True),
    "dual_area15_set":dict(bricks=True,penalty=1.5,disorder=True),
    "dual_area15_recent":dict(bricks=True,penalty=1.5,recent=True),
    "dual_area15_seed":dict(bricks=True,penalty=1.5,seed=919),
    "dual_area15_cycle":dict(bricks=True,penalty=1.5,schedule="cycle"),
    "dual_area15_meanlr":dict(bricks=True,penalty=1.5,schedule="mean"),
    "dual_area15_drift":dict(bricks=True,penalty=1.5,schedule="drift"),
}


def normalize(raw,stop,sampling=1):
    sample=raw[:stop].reshape(-1,raw.shape[-1])[::sampling]
    q=np.nanquantile(sample,[.25,.5,.75],axis=0)
    mean=np.nan_to_num(q[1]).astype(np.float32)
    std=np.nanstd(sample,axis=0)
    scale=np.where(q[2]-q[0]>1e-4,q[2]-q[0],np.where(std>1e-4,std,1)).astype(np.float32)
    ok=np.isfinite(raw)
    values=np.clip(np.where(ok,(raw-mean)/scale,0),-8,8)
    return np.concatenate([values,ok.astype(np.float32)],axis=-1)


class Net(nn.Module):
    def __init__(self,shapes):
        super().__init__()
        self.minute=nn.LSTM(shapes[0],16,batch_first=True)
        self.brick=nn.LSTM(shapes[1],16,batch_first=True)
        self.static=nn.Sequential(nn.Linear(shapes[2],32),nn.LayerNorm(32),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(64,48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(.12))
        self.activity=nn.Linear(48,2)
        self.direction=nn.Sequential(nn.Linear(50,32),nn.SiLU(),nn.Linear(32,5))

    def forward(self,m,b,c,p):
        _,(hm,_)=self.minute(m)
        _,(hb,_)=self.brick(b)
        state=self.mix(torch.cat([hm[-1],hb[-1],self.static(c)],dim=1))
        return self.activity(state),self.direction(torch.cat([state,p],dim=1))


def get_data(data_dir=DATA):
    bank=np.load(data_dir/"arrays.npz")
    folds=json.loads((data_dir/"folds.json").read_text())
    stop=folds[0]["train_stop"]
    brick=np.load(HERE/"bricks.npz")
    n=len(bank["origin_id"])
    np.testing.assert_array_equal(brick["origin_id"][:n],bank["origin_id"])
    rawbrick=brick["seq"][:n]
    # Sorting published packets by economic content retains all observed vectors,
    # while discarding their time order. Padding stays on the left.
    sortable=np.lexsort((np.nan_to_num(rawbrick[:,:,5]),np.nan_to_num(rawbrick[:,:,1]),
                        np.nan_to_num(rawbrick[:,:,0],nan=-2),rawbrick[:,:,-1]),axis=1)
    b=normalize(rawbrick,stop,3)
    data=dict(m=normalize(bank["seq"],stop,4),b=b,c=normalize(bank["static"],stop),
              bset=np.take_along_axis(b,sortable[:,:,None],axis=1))
    p=bank["p_break"]
    data["p"]=np.stack([np.nan_to_num(2*p-1),np.isfinite(p)],axis=1).astype(np.float32)
    path=pd.read_parquet(HERE/"areas.parquet").set_index("origin_id").loc[bank["origin_id"]]
    for c,side in [("cash_follow","follow"),("cash_invert","invert")]:
        np.testing.assert_allclose(bank[c],path["mark_"+side+"_base"],equal_nan=True,atol=.0001)
    for kind,cols in {"area":["follow_gain_base","follow_loss_base","invert_gain_base","invert_loss_base"],
                      "val":["mark_follow_base","mark_invert_base"]}.items():
        data[kind]=path[cols].to_numpy(dtype=np.float32)
    data["activity"]=np.stack([bank["y_reach"][:,1],bank["y_break"]],axis=-1)
    data["dir"]=bank["y_dir"][:,1:2]
    return {k:torch.from_numpy(np.ascontiguousarray(v,dtype=np.float32)) for k,v in data.items()},bank["origin_id"],folds


def loss(pred,truth,binary=False):
    observed=truth.isfinite()
    value=torch.nan_to_num(truth)
    if binary:
        err=F.binary_cross_entropy_with_logits(pred,value,reduction="none")
    else:
        err=F.smooth_l1_loss(pred,value,reduction="none",beta=.6)
    return (err*observed).sum()/observed.sum().clamp_min(1)


def payload(tensors,idx,config):
    b=tensors["bset" if config.get("disorder") else "b"][idx]
    p=tensors["p"][idx]
    return (tensors["m"][idx],b if config["bricks"] else torch.zeros_like(b),
            tensors["c"][idx],torch.zeros_like(p) if config.get("no_break") else p)


def optimization_step(net,opt,tensors,idx,config,gradient_transform=None):
    act,other=net(*payload(tensors,idx,config))
    event=loss(act,tensors["activity"][idx],True)
    direction=loss(other[:,:1],tensors["dir"][idx],True)
    cash=loss(other[:,1:3],(tensors["val"][idx]/4).clamp(-4,4))
    areas=tensors["area"][idx]
    target=(areas[:,[0,2]]-config["penalty"]*areas[:,[1,3]])/4
    area=loss(other[:,3:5],target)
    objective=direction+.5*event+.9*cash+(.8*area if config["penalty"] else 0.)
    opt.zero_grad(set_to_none=True)
    if gradient_transform is None:
        objective.backward()
    else:
        gradient_transform(net,objective,direction,.9*cash)
    grad=nn.utils.clip_grad_norm_(net.parameters(),3.)
    opt.step()
    return np.array([objective.item(),direction.item(),event.item(),cash.item(),area.item(),grad.item()])


@torch.inference_mode()
def score(net,tensors,indices,ids,fold,config):
    net.eval()
    rows=[]
    for start in range(0,len(indices),384):
        idx=indices[start:start+384]
        act,other=net(*payload(tensors,idx,config))
        act=act.sigmoid().numpy()
        hard=other[:,0].sigmoid().numpy()
        cash=4*other[:,1:3].numpy()
        area=4*other[:,3:5].numpy()
        pred=pd.DataFrame(dict(origin_id=ids[idx],fold_id=fold,p_break=act[:,1],p_move=act[:,0],
                p_follow=hard,score_follow=cash[:,0],score_invert=cash[:,1],
                path_follow=area[:,0] if config["penalty"] else np.nan,
                path_invert=area[:,1] if config["penalty"] else np.nan))
        rows.append(pred)
    return pd.concat(rows,ignore_index=True)


def run(name,t,ids,folds,folder="trained",gradient_transform=None):
    config=VARIANTS[name]
    dest=HERE/folder/name
    dest.mkdir(parents=True,exist_ok=True)
    seed=config.get("seed",173)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=Net([t[k].shape[-1] for k in ["m","b","c"]])
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.003)
    prev=0
    traces=[]
    predictions=[]
    since=time.monotonic()
    old_calibration_gap=0.
    for f in folds:
        j=f["fold_id"]
        end=f["train_stop"]
        new=np.arange(prev,end)
        historical=prev
        n_old=prev
        if config.get("use_training_mask"):
            eligible=t["training_mask"].numpy()
            new=new[eligible[new]]
            historical=np.flatnonzero(eligible[:prev])
            n_old=len(historical)
        n_replay=0 if config.get("recent") else min(len(new),n_old)
        old=rng.choice(historical,size=n_replay,replace=False) if n_replay else np.empty(0,dtype=int)
        pool=np.r_[new,old]
        records=[]
        net.train()
        rates=[]
        n_epochs=6 if j==0 else 3
        for epoch in range(n_epochs):
            lr=.0008
            sched=config.get("schedule")
            if sched=="cycle": lr*=2**(-min(2,3*epoch//n_epochs))
            if sched=="mean": lr*=7/12
            if sched=="drift" and j>0: lr*=.5+min(1.5,5.*old_calibration_gap)
            for group in opt.param_groups:group["lr"]=lr
            rates.append(lr)
            order=rng.permutation(pool)
            for idx in np.array_split(order,max(1,int(np.ceil(len(order)/192)))):
                records.append(optimization_step(net,opt,t,idx,config,gradient_transform))
        net.eval()
        idx=np.arange(f["test_start_idx"],f["test_stop"])
        result=score(net,t,idx,ids,j,config)
        predictions.append(result)
        traces.append(dict(fold_id=j,train_stop=end,new=len(new),replay=n_replay,
               lr_start=rates[0],lr_end=rates[-1],prev_resolved_break_gap=old_calibration_gap,
               updates=len(records),**dict(zip(["objective","direction","event","cash","area","grad"],
                                              np.mean(records,axis=0)))))
        # This value may only affect the NEXT fit. Restrict it to labels admitted then.
        if j+1<len(folds):
            admitted=idx<folds[j+1]["train_stop"]
            y=t["activity"][idx,1].numpy()
            mask=np.isfinite(y)&admitted
            old_calibration_gap=abs(np.mean(y[mask]-result.p_break.to_numpy()[mask])) if mask.any() else 0.
        if j in [0,21,len(folds)-1]:
            torch.save(dict(weights=net.state_dict(),config=config,fold_id=j),dest/f"fold{j}.pt")
            result.to_parquet(dest/f"sample{j}.parquet",index=False)
        prev=end
        if j%10==0: print(name,j,round(time.monotonic()-since,1),flush=True)
    pd.DataFrame(traces).to_csv(dest/"train.csv",index=False)
    pd.concat(predictions).to_parquet(dest/"predictions.parquet",index=False)
    print(name,"complete",round(time.monotonic()-since,1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("variants",nargs="*")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    if set(args.variants)-VARIANTS.keys(): parser.error("unknown variant")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    data,ids,folds=get_data(DATA/"initial" if args.preview else DATA)
    for name in args.variants or VARIANTS:
        run(name,data,ids,folds,"preview" if args.preview else "trained")
