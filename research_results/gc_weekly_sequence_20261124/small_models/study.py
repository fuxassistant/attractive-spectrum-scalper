"""Matched small-brick SSD and LSTM with separate event, side and executable-money targets."""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
DATA=RUN/"small_bricks"
sys.path.insert(0,str(RUN/"mamba"))
from mamba2_reference import Mamba2Block
from mixer import ProjectedLSTM


def norm_fit(a):
    points=a.reshape(-1,a.shape[-1])
    step=max(1,len(points)//100000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        vals=points[::step]
        q=np.nanquantile(vals,[.25,.5,.75],axis=0)
        std=np.nanstd(vals,axis=0)
    return (np.nan_to_num(q[1]).astype(np.float32),
            np.where(q[2]-q[0]>.001,q[2]-q[0],np.where(std>.001,std,1.)).astype(np.float32))


def apply_norm(a,stats):
    center,width=stats
    ok=np.isfinite(a)
    norm=np.where(ok,(a-center)/width,0.).clip(-8,8)
    return torch.from_numpy(np.ascontiguousarray(np.concatenate([norm,ok],axis=-1),dtype=np.float32))


class Panel(nn.Module):
    def __init__(self,sequence,context,mode):
        super().__init__()
        h=16
        self.projection=nn.Linear(sequence,h)
        self.norm=nn.LayerNorm(h)
        self.sequence=Mamba2Block(h,d_state=8,expand=1,headdim=8,chunk_size=8)
        self.local=nn.Sequential(nn.Linear(context,24),nn.LayerNorm(24),nn.SiLU())
        self.fusion=nn.Sequential(nn.Linear(2*h+24,36),nn.LayerNorm(36),nn.SiLU(),nn.Dropout(.12))
        self.event=nn.Linear(36,2)
        self.side=nn.Sequential(nn.Linear(38,16),nn.SiLU(),nn.Linear(16,1))
        self.cash=nn.Linear(36,4)
        if mode=="lstm":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(81021)
                self.sequence=ProjectedLSTM(h,sum(p.numel() for p in self.sequence.parameters()))

    def encode(self,raw,valid,c):
        # Move leading absent packets to the tail. Neither mixer can consume
        # that padding before the last supported packet in a causal scan.
        length=valid.sum(1).long()
        j=torch.arange(raw.shape[1],device=raw.device)[None,:]
        take=(j+raw.shape[1]-length[:,None]).clamp(0,raw.shape[1]-1)
        compact=raw.gather(1,take[:,:,None].expand_as(raw))
        active=j<length[:,None]
        h=self.projection(compact)
        trajectory=h+self.sequence(self.norm(h))
        row=torch.arange(len(raw),device=raw.device)
        final=trajectory[row,(length-1).clamp_min(0)]*(length>0)[:,None]
        mean=(trajectory*active[:,:,None]).sum(1)/length.clamp_min(1)[:,None]
        return self.fusion(torch.cat([final,mean,self.local(c)],1))

    def forward(self,raw,valid,c,p):
        state=self.encode(raw,valid,c)
        return self.event(state),self.side(torch.cat([state,p],1))[:,0],F.softplus(self.cash(state))


def selected(a,horizon):
    a=np.asarray(a,dtype=np.float32)
    if a.ndim==1:return a
    if a.shape[1]==1:return a[:,0]
    return a[:,horizon]


def data(folder):
    a=np.load(folder/"arrays.npz")
    folds=json.loads((folder/"folds.json").read_text())
    st=folds[0]["train_stop"]
    seq=a["seq"];local=a["static"]
    v=np.stack([selected(a["y_reach"],1),selected(a["y_break"],1),selected(a["y_dir"],1),
                a["cash_follow"].reshape(-1),a["cash_invert"].reshape(-1)],axis=1).astype(np.float32)
    assert np.all(v[np.isfinite(v[:,2]),0]==1)
    for index in range(3):
        assert np.isin(v[np.isfinite(v[:,index]),index],[0.,1.]).all()
    meta=pd.read_parquet(folder/"meta.parquet",columns=["origin_id","signal_ns","label_available_ns"])
    np.testing.assert_array_equal(meta.origin_id,a["origin_id"])
    t=meta.signal_ns.to_numpy();maturity=meta.label_available_ns.to_numpy()
    for fold in folds:
        stop=fold["train_stop"];first=t[fold["test_start_idx"]]
        assert t[stop-1]+30*60*10**9<first
        assert maturity[:stop].max()<first
    return dict(seq=seq,local=local,ids=a["origin_id"],folds=folds,v=v,
                ns=norm_fit(seq[:st]),nc=norm_fit(local[:st]))


def tensor_batch(d,idx,risk):
    raw=d["seq"][idx]
    if d.get("mask_index") is None:
        valid=np.isfinite(raw[:,:,0])
    else:
        valid=raw[:,:,d["mask_index"]]>0
    if not np.all(np.diff(valid.astype(np.int8),axis=1)>=0):
        raise ValueError("Expected left-padded contiguous physical packet history.")
    p=d["p"][idx]
    r=np.stack([np.nan_to_num(2*p-1),np.isfinite(p)],axis=1).astype(np.float32)
    if not risk:r.fill(0.)
    return (apply_norm(raw,d["ns"]),torch.from_numpy(valid),apply_norm(d["local"][idx],d["nc"]),
            torch.from_numpy(r))


def objective(outputs,truth):
    event,side,cash=outputs
    known=truth.isfinite()
    y=torch.nan_to_num(truth)
    def mean(x,mask):
        return (x*mask).sum()/mask.sum().clamp_min(1)
    ev=F.binary_cross_entropy_with_logits(event,y[:,:2],reduction="none")
    dr=F.binary_cross_entropy_with_logits(side,y[:,2],reduction="none")
    f,i=y[:,3],y[:,4]
    target=torch.stack([f.clamp_min(0),(-f).clamp_min(0),i.clamp_min(0),(-i).clamp_min(0)],1).clamp_max(12)/3
    money=F.smooth_l1_loss(cash,target,reduction="none",beta=.5)
    cash_mask=known[:,[3,3,4,4]]
    return mean(dr,known[:,2])+.45*mean(ev[:,0],known[:,0])+.35*mean(ev[:,1],known[:,1])+.65*mean(money,cash_mask)


def run(d,mode,risk,dest):
    dest.mkdir(parents=True,exist_ok=True)
    seed=81013
    torch.manual_seed(seed)
    net=Panel(2*d["seq"].shape[2],2*d["local"].shape[1],mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.003)
    rng=np.random.default_rng(seed)
    start=0;forecast=[];audit=[]
    for fold in d["folds"]:
        j=fold["fold_id"]
        stop=fold["train_stop"]
        new=np.arange(start,stop)
        cap=24576 if j==0 else 8192
        if len(new)>cap:new=rng.choice(new,cap,replace=False)
        old=rng.choice(start,min(len(new),start),replace=False) if start else np.empty(0,np.int64)
        pool=np.r_[new,old]
        net.train()
        losses=[]
        for epoch in range(4 if j==0 else 2):
            order=rng.permutation(pool)
            for chunk in range(0,len(order),256):
                ix=order[chunk:chunk+256]
                pred=net(*tensor_batch(d,ix,risk))
                loss=objective(pred,torch.from_numpy(d["v"][ix]))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
                losses.append(loss.item())
        net.eval()
        lo,hi=fold["test_start_idx"],fold["test_stop"]
        with torch.inference_mode():
            for chunk in range(lo,hi,512):
                ix=np.arange(chunk,min(chunk+512,hi))
                ev,side,cash=net(*tensor_batch(d,ix,risk))
                ev=ev.sigmoid().numpy()
                cash=cash.numpy()*3
                forecast.append(pd.DataFrame(dict(origin_id=d["ids"][ix],fold_id=j,
                    p_reach=ev[:,0],p_break=ev[:,1],p_follow=side.sigmoid().numpy(),
                    ev_follow=cash[:,0]-cash[:,1],ev_invert=cash[:,2]-cash[:,3])))
        audit.append(dict(fold=j,train_stop=stop,new_train=len(new),replayed=len(old),updates=len(losses),
                         mean_loss=float(np.mean(losses)),test_first=lo,test_stop=hi))
        if j in [0,21,43]:
            torch.save(dict(network=net.state_dict(),mode=mode,risk=risk,fold=j),dest/f"fold{j}.pt")
        if j%8==0: print(mode,risk,j,hi-lo,flush=True)
        start=stop
    temp=dest/"predictions.part"
    pd.concat(forecast,ignore_index=True).to_parquet(temp,index=False)
    temp.replace(dest/"predictions.parquet")
    temp=dest/"fits.part"
    pd.DataFrame(audit).to_csv(temp,index=False)
    temp.replace(dest/"fits.csv")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("models",nargs="*",default=["lstm_break","lstm_no_break","ssd_break","ssd_no_break"])
    parser.add_argument("--folder",type=Path,default=DATA)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--mask-index",type=int)
    args=parser.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    d=data(args.folder)
    channels=json.loads((args.folder/"schema.json").read_text())["channels"]
    d["mask_index"]=channels.index("observed") if args.mask_index is None else args.mask_index
    if args.smoke:d["folds"]=d["folds"][:1]
    original_break=d["v"][:,1].copy()
    for name in args.models:
        if name not in {k+"_"+kind for k in ["lstm","ssd"] for kind in ["break","no_break","fast","fast_no_feature"]}:raise ValueError(name)
        early="fast" in name
        risk="no_" not in name
        if args.smoke:d["p"]=np.full(len(d["ids"]),np.nan,np.float32)
        else:
            source=np.load(HERE/("early_risk.npz" if early else "risk.npz"))
            np.testing.assert_array_equal(source["origin_id"],d["ids"])
            d["p"]=source["p"]
            d["v"][:,1]=source["y"] if early else original_break
        dest=HERE/("smoke" if args.smoke else "trained")/name
        if (dest/"predictions.parquet").exists():
            receipt=pd.read_parquet(dest/"predictions.parquet",columns=["origin_id"])
            lo=d["folds"][0]["test_start_idx"];hi=d["folds"][-1]["test_stop"]
            np.testing.assert_array_equal(receipt.origin_id,d["ids"][lo:hi])
            continue
        run(d,name.split("_")[0],risk,dest)
