"""Multitask snapshot, set and GRU models with embargoed daily/weekly adaptation."""
import argparse
import copy
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from .dataset import OUT,GEOM,CLOCKS,KINDS,NS

SEEDS=(137,269,389)
WARM_DAYS=35
EPOCHS=20
ADAPT_EPOCHS=2
BATCH=256
TARGETS=["returned","profit4","loss8","cap4","uncapped","gain4","damage4"]
SCORES=["returned","profit4","loss8","cap4","uncapped","decomposed"]


def geometry(f):
    x=f[GEOM].copy()
    for col in ("minutes","elapsed","n","prior_visits"):
        x[col]=np.log1p(x[col].clip(lower=0))
    for key,labels in (("kind",KINDS),("clock",CLOCKS)):
        for label in labels:
            x[key+"_"+label]=f[key].eq(label).astype(float)
    return x.to_numpy(dtype=np.float32)


class Normalizer:
    def __init__(self,values,fit):
        v=values[fit].reshape(-1,values.shape[-1])
        self.center=np.nan_to_num(np.nanmedian(v,axis=0)).astype(np.float32)
        q=np.nanpercentile(v,[10,90],axis=0)
        width=(q[1]-q[0])/2.563
        fallback=np.nanstd(v,axis=0)
        self.scale=np.nan_to_num(np.where(width>.01,width,np.maximum(.1,fallback)),nan=1.).astype(np.float32)

    def transform(self,v):
        raw=(v-self.center)/self.scale
        bounded=np.clip(np.nan_to_num(raw,nan=0.,posinf=6.,neginf=-6.),-6,6)
        return np.concatenate([bounded,np.isfinite(v)],axis=-1).astype(np.float32)


def labels(f):
    y4=f.pnl4.to_numpy()
    yi=f.pnl_inf.to_numpy()
    return np.column_stack([f.ret,np.where(np.isfinite(y4),y4>0,np.nan),
        np.where(np.isfinite(yi),yi< -8,np.nan),y4/4,yi/10,
        np.maximum(0,y4)/4,np.maximum(0,-y4)/4]).astype(np.float32)


@dataclass
class Data:
    geom: torch.Tensor
    snap: torch.Tensor
    renko: torch.Tensor
    clock: torch.Tensor
    rn: torch.Tensor
    cn: torch.Tensor
    y: torch.Tensor

    def batch(self,idx):
        return tuple(v[idx] for v in (self.geom,self.snap,self.renko,self.clock,self.rn,self.cn))


def tensor(v):
    return torch.from_numpy(np.ascontiguousarray(v))


def prepare(f,streams,fit=None,normalizers=None):
    views=[geometry(f)]+[streams[key] for key in ("snap","renko","clock")]
    if normalizers is None: normalizers=[Normalizer(v,fit) for v in views]
    xs=[tensor(norm.transform(v)) for v,norm in zip(views,normalizers)]
    return Data(*xs,tensor(f.nr.to_numpy(np.int64)),tensor(f.nc.to_numpy(np.int64)),tensor(labels(f))),normalizers


class Lane(nn.Module):
    def __init__(self,dim,mode):
        super().__init__()
        self.emb=nn.Sequential(nn.Linear(dim,16),nn.LayerNorm(16),nn.SiLU())
        self.gru=nn.GRU(16,16,batch_first=True) if mode=="gru" else None

    def forward(self,x,n):
        # Move the data against the left edge and read the final valid state.
        length=x.shape[1]
        k=torch.arange(length,device=x.device).expand(x.shape[0],-1)
        reverse=(k+length-n[:,None]).clamp(min=0,max=length-1)
        moved=torch.gather(x,1,reverse.unsqueeze(-1).expand(-1,-1,x.shape[-1]))
        values=self.emb(moved)
        if self.gru is not None:
            hidden,_=self.gru(values)
            end=hidden[torch.arange(len(n),device=x.device),(n-1).clamp(min=0)]
        else:
            end=(values*(k<n[:,None]).unsqueeze(-1)).sum(1)/n.clamp(min=1).unsqueeze(1)
        return end*(n>0).unsqueeze(1)


class Model(nn.Module):
    def __init__(self,data,mode):
        super().__init__()
        self.mode=mode
        size=data.geom.shape[-1]
        if mode!="geometry": size+=data.snap.shape[-1]
        if mode in ("set","gru"):
            self.renko_lane=Lane(data.renko.shape[-1],mode)
            self.clock_lane=Lane(data.clock.shape[-1],mode)
            size+=32
        self.head=nn.Sequential(nn.Linear(size,32),nn.LayerNorm(32),nn.SiLU(),
                                nn.Linear(32,24),nn.SiLU(),nn.Linear(24,len(TARGETS)))

    def forward(self,geom,snap,renko,clock,rn,cn):
        pack=[geom]
        if self.mode!="geometry": pack.append(snap)
        if self.mode in ("set","gru"):
            pack.extend((self.renko_lane(renko,rn),self.clock_lane(clock,cn)))
        return self.head(torch.cat(pack,dim=1))


def objective(pred,y):
    valid=torch.isfinite(y)
    known=torch.nan_to_num(y)
    binary=F.binary_cross_entropy_with_logits(pred[:,:3],known[:,:3],reduction="none")
    residual=(pred[:,3:]-known[:,3:])**2
    error=torch.cat([binary,residual],dim=1)*valid
    # Equal task weighting; raw-unit scale used for cap4 and the uncapped tail.
    return (error.sum(0)/valid.sum(0).clamp(min=1)).mean()


def train_epochs(model,data,indices,epochs,rate,seed):
    if not len(indices): return
    rng=np.random.default_rng(seed)
    optimizer=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.025)
    model.train()
    for _ in range(epochs):
        shuffled=rng.permutation(indices)
        for begin in range(0,len(shuffled),BATCH):
            ix=shuffled[begin:begin+BATCH]
            optimizer.zero_grad(set_to_none=True)
            pred=model(*data.batch(ix))
            loss=objective(pred,data.y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()


@torch.inference_mode()
def predict(model,data,idx):
    model.eval()
    result=[]
    for begin in range(0,len(idx),512):
        raw=model(*data.batch(idx[begin:begin+512]))
        result.append(torch.cat([torch.sigmoid(raw[:,:3]),raw[:,3:4]*4,raw[:,4:5]*10,
                                 (raw[:,5:6]-raw[:,6:7])*4],dim=1).numpy())
    return np.concatenate(result) if result else np.empty((0,len(SCORES)))


def mature_window(f,first,date,days=WARM_DAYS):
    recent=sorted(f.loc[f.day<date,"day"].unique())[-days:]
    # Conservative label maturity even when a position settles early.
    return np.flatnonzero(f.day.isin(recent)&(f.deadline+100_000_000<first))


def encoded_score(raw):
    return pd.DataFrame(raw,columns=SCORES)


def model_digest(states):
    h=hashlib.sha256()
    for state in states:
        for key,v in sorted(state.items()):
            h.update(key.encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()


def run(mode,strategies):
    torch.set_num_threads(2)
    f=pd.read_parquet(OUT/"rows.parquet")
    streams=np.load(OUT/"streams.npz")
    tr=np.flatnonzero(f.split.eq("train"))
    non=np.flatnonzero(~f.split.eq("train"))
    cutoff=f.loc[non,"signal"].min()
    assert (f.iloc[tr].deadline+100_000_000<cutoff).all()
    data,norm=prepare(f,streams,tr)
    models=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=Model(data,mode)
        train_epochs(model,data,tr,EPOCHS,.0015,seed)
        models.append(model)
    archive=dict(mode=mode,seeds=SEEDS,normalizers=[(n.center.tolist(),n.scale.tolist()) for n in norm],
                 states=[m.state_dict() for m in models],training_end=f.loc[tr,"day"].max())
    torch.save(archive,OUT/(mode+".pt"))
    digest=model_digest(archive["states"])
    records=[];audits=[]
    key=f[["id","day","signal","n","split"]]
    periods=pd.to_datetime(f.day).dt.to_period("W-SUN").astype(str)
    for strategy in strategies:
        grouping={"frozen":["future"]*len(f),"daily":f.day,"weekly":periods}[strategy]
        labels_by=pd.Series(grouping,index=f.index)
        all_history=[]
        for group,indices in f.iloc[non].groupby(labels_by.iloc[non]).groups.items():
            idx=np.array(list(indices),dtype=int)
            earliest=int(f.signal.iloc[idx].min()); day=f.day.iloc[idx].min()
            history=tr if strategy=="frozen" else mature_window(f,earliest,day)
            adapted=models
            if strategy!="frozen":
                adapted=[copy.deepcopy(m) for m in models]
                for seed,m in zip(SEEDS,adapted):
                    train_epochs(m,data,history,ADAPT_EPOCHS,.0004,seed)
            # Training thresholds from mature first visits for first-only admission and
            # from all mature profiles for the all-visits comparison.
            score=np.mean([predict(m,data,idx) for m in adapted],axis=0)
            hist=np.mean([predict(m,data,history) for m in adapted],axis=0)
            target=key.iloc[idx].reset_index(drop=True).join(encoded_score(score))
            for scope,mask in [("first",f.n.iloc[history].to_numpy()==1),("all",np.ones(len(history),bool))]:
                for col_ix,col in enumerate(("returned","profit4","loss8","cap4","uncapped","decomposed")):
                    for q in (.25,.75):
                        target[f"{scope}_{col}_q{int(100*q)}"]=np.quantile(hist[mask,col_ix],q)
            target["mode"]=mode;target["strategy"]=strategy
            records.append(target)
            audits.append(dict(mode=mode,strategy=strategy,group=group,day=day,history_n=len(history),
                history_start=f.day.iloc[history].min(),history_end=f.day.iloc[history].max(),
                last_maturity=int((f.deadline.iloc[history]+100_000_000).max()),first_signal=earliest))
            if strategy!="frozen": del adapted
        print(mode,strategy,len(records),flush=True)
    pd.concat(records,ignore_index=True).to_parquet(OUT/(mode+"_predictions.parquet"),index=False)
    pd.DataFrame(audits).to_csv(OUT/(mode+"_folds.csv"),index=False)
    (OUT/(mode+"_hash.json")).write_text(json.dumps(dict(initial=digest)),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["geometry","snapshot","set","gru"],required=True)
    parser.add_argument("--strategies",nargs="+",default=["frozen","weekly","daily"])
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.mode,args.strategies)
