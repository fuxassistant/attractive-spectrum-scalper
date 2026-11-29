"""Temporal controller models and train-prefix transforms at the first observable profitable gate."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
for _env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_env]="2"

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .profit_sequence_data import DEST, SOURCE, KEY, STATIC, PRICE, FLOW, ORDERS


N_ARM=len(ORDERS)
N_TASK=6
REGRESSION=["delta_net_r","delta_mae_r","delta_giveback_r"]
EVENTS=["tail_loss_025r","strict","favorable"]
RAW=["net","mae","dd","hold"]


def configure(seed,device):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if device=="cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def read_x(dates,root=DEST):
    frames=[]
    arrays=[]
    for date in dates:
        folder=root/"tapes"/date
        frames.append(pd.read_parquet(folder/"meta.parquet"))
        arrays.append(np.load(folder/"x.npy",allow_pickle=False))
    return pd.concat(frames,ignore_index=True),np.concatenate(arrays,axis=0)


def read_raw(meta,source=SOURCE):
    fields=[f"{m}_{arm}" for arm in ORDERS for m in RAW]
    pieces=[]
    for date,group in meta.groupby("date",sort=False):
        import pyarrow.parquet as pq
        path=source/"days"/(str(date)+".parquet")
        cols=pq.ParquetFile(path).schema_arrow.names
        available=[c for c in fields if c in cols]
        y=pd.read_parquet(path,columns=KEY+available)
        if not group.empty and set(available)!=set(fields):
            raise ValueError("Missing gated targets for "+str(date))
        joined=group[KEY].merge(y,how="left",on=KEY,validate="one_to_one",sort=False)
        z=joined[fields].to_numpy(dtype="float32").reshape(len(joined),N_ARM,len(RAW))
        pieces.append((group.index,z))
    result=np.full((len(meta),N_ARM,len(RAW)),np.nan,np.float32)
    for idx,values in pieces:
        result[idx]=values
    return result


def targets(raw,risk):
    r=risk[:,None].astype(np.float64)
    net,mae,dd=raw[:,:,0].astype(float),raw[:,:,1].astype(float),raw[:,:,2].astype(float)
    current=np.stack([(net-net[:,:1])/r,(mae-mae[:,:1])/r,(dd-dd[:,:1])/r,
        net-net[:,:1]<-.25*r,(net>=.5*r-1e-6)&(mae<=.75*r+1e-6)&(dd<=r+1e-6),
        (net>1e-6)&(mae<=1.5*r+1e-6)&(dd<=2*r+1e-6)],axis=2).astype("float32")
    return current,np.isfinite(raw).all(axis=(1,2))


def _moments(x):
    valid=np.isfinite(x)
    count=valid.sum(axis=0)
    mu=np.nansum(x,axis=0,dtype=np.float64)/np.maximum(count,1)
    sd=np.sqrt(np.nansum((x-mu)**2,axis=0,dtype=np.float64)/np.maximum(count,1))
    return mu.astype("float32"),np.where(sd<.00001,1,sd).astype("float32")


def channel_ids(mode):
    if mode=="price":
        return np.arange(len(PRICE))
    if mode=="flow":
        return np.arange(len(PRICE),len(PRICE)+len(FLOW))
    if mode=="joint":
        return np.arange(len(PRICE)+len(FLOW))
    raise ValueError(mode)


def make_scaler(m,s,rows,config):
    secs=config["seconds"]
    cols=channel_ids(config["mode"])
    rng=np.random.default_rng(9917)
    n=min(125000,len(rows)*secs)
    sampled=rows[rng.integers(0,len(rows),size=n)]
    t=s.shape[1]-1-rng.integers(0,secs,size=n)
    mu,sd=_moments(s[sampled,t][:,cols])
    sm,ss=_moments(m.iloc[rows][STATIC].to_numpy(dtype="float32"))
    return dict(mu=mu,sd=sd,sm=sm,ss=ss)


def normalized(x,mu,sd):
    mask=np.isfinite(x)
    z=np.where(mask,np.clip((x-mu)/sd,-8,8),0).astype("float32")
    return np.concatenate([z,mask.astype("float32")],axis=-1)


def transform(m,s,rows,config,scaler):
    ids=channel_ids(config["mode"])
    window=s[rows,-config["seconds"]:]
    x=normalized(window[:,:,ids],scaler["mu"],scaler["sd"])
    if config.get("shuffle_order"):
        # Same perturbation for sibling targets at the same observable timestamp, including on validation.
        # Final frame remains intact; bag statistics are unchanged.
        clocks=m.gate_ns.to_numpy()[rows].astype(np.uint64)
        scores=clocks[:,None] ^ (np.arange(x.shape[1]-1,dtype=np.uint64)[None,:]+np.uint64(29187))
        scores=(scores^(scores>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        scores=(scores^(scores>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        scores^=scores>>np.uint64(31)
        perm=np.argsort(scores,axis=1)
        x[:,:-1]=np.take_along_axis(x[:,:-1],perm[:,:,None],axis=1)
    static=normalized(m.iloc[rows][STATIC].to_numpy(dtype="float32"),scaler["sm"],scaler["ss"])
    return np.ascontiguousarray(x),np.ascontiguousarray(static)


class TemporalNet(nn.Module):
    def __init__(self,nchannels,nstatic,config):
        super().__init__()
        self.arch=config["arch"]
        hidden=config.get("hidden",32)
        seconds=config["seconds"]
        if self.arch=="summary":
            dim=nchannels*5
        elif self.arch=="cnn":
            self.project=nn.Conv1d(nchannels,hidden,1)
            self.filters=nn.ModuleList([nn.Sequential(nn.Conv1d(hidden,hidden,3,padding=k,dilation=k),
                nn.GroupNorm(4,hidden),nn.GELU()) for k in [1,3,9]])
            dim=hidden*2
        elif self.arch=="gru":
            self.project=nn.Linear(nchannels,hidden)
            self.gru=nn.GRU(hidden,hidden,batch_first=True)
            dim=hidden*2
        elif self.arch=="transformer":
            if seconds%3:
                raise ValueError("Transformer uses three-second historical patches")
            self.project=nn.Linear(nchannels*3,hidden)
            count=seconds//3
            pos=torch.arange(count)[:,None].float()
            div=torch.exp(-np.log(10000)*torch.arange(0,hidden,2).float()/hidden)
            enc=torch.empty(count,hidden)
            enc[:,0::2]=torch.sin(pos*div)
            enc[:,1::2]=torch.cos(pos*div)
            self.register_buffer("positions",enc)
            block=nn.TransformerEncoderLayer(d_model=hidden,nhead=4,dim_feedforward=hidden*2,dropout=.05,
                batch_first=True,activation="gelu")
            self.encoder=nn.TransformerEncoder(block,2,enable_nested_tensor=False)
            dim=hidden*2
        else:
            raise ValueError(self.arch)
        self.static=nn.Sequential(nn.Linear(nstatic,32),nn.GELU(),nn.LayerNorm(32))
        self.head=nn.Sequential(nn.Linear(dim+32,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.10),
            nn.Linear(64,48),nn.GELU(),nn.Linear(48,N_ARM*N_TASK))

    def forward(self,x,static):
        if self.arch=="summary":
            h=torch.cat([x.mean(1),x.std(1,unbiased=False),x.amin(1),x.amax(1),x[:,-1]],-1)
        elif self.arch=="cnn":
            z=self.project(x.transpose(1,2))
            for layer in self.filters:
                z=z+layer(z)
            h=torch.cat([z[:,:,-1],z.mean(2)],-1)
        elif self.arch=="gru":
            z,_=self.gru(torch.tanh(self.project(x)))
            h=torch.cat([z[:,-1],z.mean(1)],-1)
        else:
            z=self.project(x.reshape(x.shape[0],x.shape[1]//3,-1))+self.positions
            z=self.encoder(z)
            h=torch.cat([z[:,-1],z.mean(1)],-1)
        return self.head(torch.cat([h,self.static(static)],dim=-1)).reshape(len(x),N_ARM,N_TASK)


def prediction(raw,scale):
    p=raw.copy()
    p[:,:,:3]=p[:,:,:3]*scale["ys"]+scale["ym"]
    p[:,:,3:]=1/(1+np.exp(-np.clip(p[:,:,3:],-25,25)))
    p[:,0,:4]=0
    return p


def pick(p,risk,mode):
    delta=p[:,:,0]*risk[:,None]
    if mode=="guard":
        delta=delta-.25*np.maximum(0,p[:,:,1]*risk[:,None])-.15*risk[:,None]*p[:,:,3]
    elif mode!="net":
        raise ValueError(mode)
    delta[:,1:] -= .03
    delta[:,0]=0
    return np.round(delta,8).argmax(axis=1)


def signature(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:15]
