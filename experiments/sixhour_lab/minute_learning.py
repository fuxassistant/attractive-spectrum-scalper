"""Learn attainable price paths on the separate, timestamped minute-bar archive."""
import argparse
import json
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from .minute_profiles import DEST,BANKS

FIELDS=("back_net_low","back_net_high","away_net_low","away_net_high",
        "back_take_low","back_take_high","away_take_low","away_take_high")
FORECAST=DEST/"forecast_v2"
METRICS=DEST/"metrics_v2"


def coordinates(f):
    return np.stack([np.ones(len(f)),f.room,np.log1p(f.risk),f.minutes/120.,f.side,
        f.phase.eq(0),f.phase.eq(1),f.bank.eq("dwell"),f.bank.eq("asia")],axis=1).astype("float32")


def target(f):
    value=[];prob=[]
    for a in ("back","away"):
        status=f[a+"_status"]
        for bound in ("low","high"):
            value.append((f[a+"_"+bound]-.45*status.ne(5))/f.risk)
            hit=status.eq(1)|(status.eq(4)&(bound=="high"))
            prob.append(hit.astype(float).where(status.ne(0)))
    return np.stack(value+prob,axis=1).astype("float32")


class Net(nn.Module):
    def __init__(self,kind,width):
        super().__init__()
        self.kind=kind
        self.encoder=nn.GRU(8,width,batch_first=True) if kind in ("gru","shuffle") else nn.Linear(8,width)
        input_width=9 if kind=="geometry" else 9+width
        self.readout=nn.Sequential(nn.Linear(input_width,width),nn.Tanh(),nn.Linear(width,8))

    def forward(self,g,s):
        if self.kind=="geometry": vec=g
        else:
            if self.kind in ("gru","shuffle"):
                _,state=self.encoder(s)
                z=state[-1]
            elif self.kind=="set": z=torch.tanh(self.encoder(s)).mean(dim=1)
            else: z=torch.tanh(self.encoder(s[:,-1]))
            vec=torch.cat([g,z],dim=1)
        h=self.readout[1](self.readout[0](vec))
        return self.readout[2](h),h


def train(f,seq,variant,seed,epochs,width,device,pre_end):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    if variant=="shuffle":
        # Per-observation permutation, independent of label and data values.
        p=np.random.default_rng(9173).random(seq.shape[:2]).argsort(axis=1)
        seq=np.take_along_axis(seq,p[:,:,None],axis=1)
    g=torch.from_numpy(coordinates(f)).to(device)
    s=torch.from_numpy(np.clip(seq,-10,10)).to(device)
    y=target(f)
    mask=torch.from_numpy(np.isfinite(y)).to(device)
    truth=torch.from_numpy(np.nan_to_num(y)).to(device)
    daily=f.groupby("day").day.transform("size").to_numpy(dtype=float)
    ids=np.flatnonzero((f.day<pre_end)&np.isfinite(y).any(axis=1))
    weights=torch.from_numpy((np.median(daily[ids])/daily).astype("float32")).to(device)
    model=Net(variant,width).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.002)
    for epoch in range(epochs):
        model.train()
        for ix in np.array_split(rng.permutation(ids),max(1,len(ids)//512)):
            idx=torch.as_tensor(ix,device=device)
            p,_=model(g[idx],s[idx])
            v=(p[:,:4]-truth[idx,:4]).square()
            h=torch.nn.functional.binary_cross_entropy_with_logits(p[:,4:],truth[idx,4:],reduction="none")
            m=mask[idx]*weights[idx,None]
            loss=(torch.cat([v,h],dim=1)*m).sum()/m.sum().clamp(min=1)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
    model.eval()
    pa=[]; features=[]
    with torch.inference_mode():
        for j in range(0,len(f),2048):
            p,z=model(g[j:j+2048],s[j:j+2048])
            p[:,4:]=torch.sigmoid(p[:,4:])
            pa.append(p.cpu().numpy())
            features.append(z.cpu().numpy())
    return np.vstack(pa),np.vstack(features),model


def adaptive(f,p,z,pre_end):
    days=pd.DatetimeIndex(pd.to_datetime(sorted(f.day.unique())))
    by=np.searchsorted(days.to_numpy(),pd.to_datetime(f.day).to_numpy())
    n=len(days)
    # A regularized local correction around the fixed encoder. The common mask
    # keeps all paired paths on equal coverage for estimating marginal value.
    x=np.column_stack([np.ones(len(f)),z]).astype(float)
    y=target(f)
    err=(y-p).astype(float)
    k=x.shape[1]
    xx=np.zeros((n,k,k)); xy=np.zeros((n,k,8))
    idx=np.searchsorted(by,np.arange(n+1))
    for d in range(n):
        a,b=idx[d:d+2]
        ok=np.isfinite(err[a:b]).all(axis=1)
        if not ok.any(): continue
        loc=x[a:b][ok]
        xx[d]=loc.T@loc/len(loc)
        xy[d]=loc.T@err[a:b][ok]/len(loc)
    psxx=np.concatenate([np.zeros_like(xx[:1]),np.cumsum(xx,axis=0)])
    psxy=np.concatenate([np.zeros_like(xy[:1]),np.cumsum(xy,axis=0)])
    hold=days>=pre_end
    forecasts={"frozen":p.copy()}
    for clock in ("daily","weekly"):
        out=np.full(p.shape,np.nan,dtype=np.float32)
        periods=days if clock=="daily" else days.to_period("W-SUN").start_time
        for key in np.unique(periods[hold]):
            ids=np.flatnonzero(hold&(periods==key))
            first,last=int(ids[0]),int(ids[-1])+1
            lo=days.searchsorted(days[first]-pd.Timedelta(days=84))
            coeff=np.linalg.solve(psxx[first]-psxx[lo]+np.eye(k)*18.,psxy[first]-psxy[lo])
            l,r=idx[first],idx[last]
            out[l:r]=p[l:r]+x[l:r]@coeff
        forecasts[clock]=out
    return forecasts


def run(variant,seed,epochs,width,pre_end,device):
    name=f"{pre_end}_{variant}_{seed}_{width}_{epochs}"
    dest=FORECAST
    dest.mkdir(exist_ok=True)
    if (dest/(name+"_receipt.json")).is_file(): return
    f=pd.read_parquet(DEST/"profiles.parquet")
    seq=np.load(DEST/"sequence.npy",mmap_mode="r")
    assert len(f)==len(seq) and f.minute.is_monotonic_increasing
    start=datetime.now(timezone.utc)
    p,z,net=train(f,seq,variant,seed,epochs,width,device,pre_end)
    forecasts=adaptive(f,p,z,pre_end)
    idx=f.day.ge(pre_end).to_numpy()
    for clock,preds in forecasts.items():
        # Sort lower/upper forecasts at the current row without any label calibration.
        preds=np.sort(preds.reshape(len(f),4,2),axis=2).reshape(len(f),8)
        preds[:,4:]=preds[:,4:].clip(0,1)
        frame=f.loc[idx,["day","bank","minute"]].copy()
        frame[list(FIELDS)]=preds[idx]
        frame.to_parquet(dest/(name+"_"+clock+".parquet"),index=False,compression="zstd")
    torch.save(net.cpu().state_dict(),dest/(name+".pt"))
    end=datetime.now(timezone.utc)
    info=dict(variant=variant,seed=seed,width=width,epochs=epochs,pre_end=pre_end,
        device=device,train=int((~idx).sum()),future=int(idx.sum()),start=start.isoformat(),end=end.isoformat())
    (dest/(name+"_receipt.json")).write_text(json.dumps(info,indent=2))
    print(name,info,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--variants",nargs="+",default=["geometry","last","set","gru","shuffle"])
    p.add_argument("--seeds",nargs="+",type=int,default=[41,137,389])
    p.add_argument("--epochs",type=int,default=14)
    p.add_argument("--width",type=int,default=20)
    p.add_argument("--pre-end",default="2019-01-01")
    p.add_argument("--device",default="auto")
    args=p.parse_args()
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for seed in args.seeds:
            for variant in args.variants:
                run(variant,seed,args.epochs,args.width,args.pre_end,device)
