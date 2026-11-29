"""Predict future level distributions from ordinary market patches; transfer the encoder to POI onsets."""
import copy
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from torch import nn

from .data import OUT, CHANNELS, CONTEXT, DISTANCES, EVENTS, HORIZONS, OFFSETS


SIZES = (len(OFFSETS)+1,len(DISTANCES)+1,len(DISTANCES)+1)
EVENT_SIZES = (3,3,3,2)
SEEDS = (713,1457)
GEOMETRY = ["width","x_spread","x_range300","x_eff60","x_move60","x_move300",
            "x_minutes_from_london","x_vwap_sd300","x_near60"]


def scaling(x):
    flat=x.reshape(-1,x.shape[-1])
    q=np.nanpercentile(flat,[25,50,75],axis=0)
    loc=np.nan_to_num(q[1],nan=0.)
    scale=np.nan_to_num(q[2]-q[0],nan=1.)
    return loc.astype("float32"),np.where(scale>1.e-4,scale,1.).astype("float32")


def transform(x,stats):
    norm=np.clip((x-stats[0])/stats[1],-8,8)
    return np.concatenate([np.nan_to_num(norm),~np.isfinite(x)],axis=-1).astype("float32")


class Predictor(nn.Module):
    def __init__(self, nseq, nctx):
        super().__init__()
        self.encoder=nn.GRU(nseq,32,batch_first=True)
        self.level=nn.Linear(32,len(HORIZONS)*sum(SIZES))
        self.state=nn.Sequential(nn.Linear(32+nctx,32),nn.SiLU(),nn.Linear(32,sum(EVENT_SIZES)))

    def forward(self,seq,context=None):
        _,hidden=self.encoder(seq)
        h=hidden[0]
        levels=self.level(h).reshape(-1,len(HORIZONS),sum(SIZES)).split(SIZES,dim=-1)
        states=self.state(torch.cat([h,context],dim=1)).split(EVENT_SIZES,dim=-1) if context is not None else ()
        return levels,states


def masked_loss(logits,target):
    flat=logits.reshape(-1,logits.shape[-1])
    return nn.functional.cross_entropy(flat,target.reshape(-1),ignore_index=-1,reduction="sum") / target.ge(0).sum().clamp_min(1)


def fit(model,seq,level,indices,epochs,seed,ctx=None,state=None):
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0025,weight_decay=.002)
    batch=256 if ctx is None else 96
    model.train()
    for _ in range(epochs):
        order=rng.permutation(indices)
        for lo in range(0,len(order),batch):
            ix=order[lo:lo+batch]
            outs,other=model(seq[ix],ctx[ix] if ctx is not None else None)
            loss=sum(masked_loss(z,level[ix,:,k]) for k,z in enumerate(outs))/len(outs)
            if state is not None:
                loss=loss*.4+sum(masked_loss(z,state[ix,k]) for k,z in enumerate(other))/len(other)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()


@torch.no_grad()
def predict(model,seq,ctx=None):
    model.eval()
    levels=[[] for _ in SIZES]
    states=[[] for _ in EVENT_SIZES]
    for sl in range(0,len(seq),512):
        index=slice(sl,sl+512)
        level,state=model(seq[index],ctx[index] if ctx is not None else None)
        for dest,z in zip(levels,level):
            dest.append(z.softmax(-1).cpu().numpy())
        for dest,z in zip(states,state):
            dest.append(z.softmax(-1).cpu().numpy())
    return [np.concatenate(a) for a in levels],[np.concatenate(a) for a in states if a]


def monotone_excursion(arr, endpoint, upper):
    """A visited level must include the endpoint and every earlier forecasted visit."""
    tail=1-np.cumsum(arr,axis=-1)[...,:-1]
    tail=np.sort(np.clip(tail,0,1),axis=1)
    cdf=np.cumsum(endpoint,axis=-1)[...,:-1]
    n=len(DISTANCES)
    end_tail=1-cdf[...,n:] if upper else cdf[...,:n][...,::-1]
    tail=np.maximum.accumulate(np.maximum(tail,np.clip(end_tail,0,1)),axis=1)
    return np.concatenate([1-tail[...,:1],tail[...,:-1]-tail[...,1:],tail[...,-1:]],axis=-1)


def analog_levels(labels,neighbors):
    out=[]
    for k,size in enumerate(SIZES):
        y=labels[neighbors,: ,k]
        counts=np.stack([(y==c).sum(axis=1)+.5 for c in range(size)],axis=-1)
        out.append(counts/counts.sum(axis=-1,keepdims=True))
    return out


def controls(meta, tr, fut, lev, event):
    raw=meta[GEOMETRY].to_numpy(dtype="float32")
    geometry=transform(raw,scaling(raw[tr]))
    nearest=NearestNeighbors(n_neighbors=min(128,len(tr))).fit(geometry[tr])
    neighbors=tr[nearest.kneighbors(geometry[fut],return_distance=False)]
    levels=analog_levels(lev,neighbors)
    states=[]; priors=[]; models=[]
    for j,k in enumerate(EVENT_SIZES):
        known=tr[event[tr,j]>=0]
        m=HistGradientBoostingClassifier(max_iter=16,max_leaf_nodes=7,min_samples_leaf=40,
                                          early_stopping=False,random_state=91)
        m.fit(geometry[known],event[known,j])
        pr=np.zeros((len(fut),k))
        pr[:,m.classes_]=m.predict_proba(geometry[fut])
        states.append(pr)
        p=np.bincount(event[known,j],minlength=k)+.5
        priors.append(np.tile(p/p.sum(),(len(fut),1)))
        models.append(m)
    base=[]
    for j,k in enumerate(SIZES):
        y=lev[tr,:,j]
        counts=np.stack([(y==c).sum(axis=0)+.5 for c in range(k)],axis=-1)
        base.append(np.tile(counts/counts.sum(axis=-1,keepdims=True),(len(fut),1,1)))
    joblib.dump(dict(scaling=scaling(raw[tr]),neighbors=nearest,geometry=GEOMETRY,
                     neighbor_labels=lev[tr],state_models=models),OUT/"geometry.joblib",compress=3)
    return {"prior":(base,priors),"geometry":(levels,states)}


def main():
    tic=time.perf_counter()
    pre=np.load(OUT/"pretrain.npz")
    source=np.load(OUT/"visits.npz")
    meta=pd.read_parquet(OUT/"origins.parquet")
    xpre,ypre=pre["X"],pre["levels"]
    x,lev,ev=source["X"],source["levels"],source["events"]
    assert np.array_equal(source["day"],meta.date) and max(pre["day"])<"2026-04-01"
    tr=np.flatnonzero(meta.split.eq("train"))
    fut=np.flatnonzero(meta.split.ne("train"))
    assert meta.date.iloc[tr].max()<meta.date.iloc[fut].min()
    raw=meta[CONTEXT].to_numpy(dtype="float32")
    sseq=scaling(xpre[::4]);sctx=scaling(raw[tr])
    torch.set_num_threads(3)
    device="cuda" if torch.cuda.is_available() else "cpu"
    ts=lambda a: torch.from_numpy(a).to(device)
    X=ts(transform(x,sseq));Xp=ts(transform(xpre,sseq))
    C=ts(transform(raw,sctx));Y=ts(lev.astype("int64"));Yp=ts(ypre.astype("int64"));E=ts(ev.astype("int64"))
    predictions=controls(meta,tr,fut,lev,ev)
    trained={};model_times={}
    for seed in SEEDS:
        start=time.perf_counter()
        torch.manual_seed(seed)
        premodel=Predictor(X.shape[-1],C.shape[-1]).to(device)
        fit(premodel,Xp,Yp,np.arange(len(xpre)),6,seed)
        trained[f"pre_{seed}"]=copy.deepcopy(premodel.state_dict())
        predictions[f"pre_{seed}"]=predict(premodel,X[fut])
        for name in ("scratch","ssl","frozen"):
            torch.manual_seed(seed+1)
            net=Predictor(X.shape[-1],C.shape[-1]).to(device)
            if name!="scratch":
                net.encoder.load_state_dict(premodel.encoder.state_dict())
            if name=="frozen":
                net.encoder.requires_grad_(False)
            fit(net,X,Y,tr,8,seed+2,C,E)
            trained[f"{name}_{seed}"]=copy.deepcopy(net.state_dict())
            predictions[f"{name}_{seed}"]=predict(net,X[fut],C[fut])
        model_times[seed]=round(time.perf_counter()-start,2)
        print(seed,model_times[seed],flush=True)
    torch.save({name:{k:v.cpu() for k,v in weights.items()} for name,weights in trained.items()},OUT/"weights.pt")
    np.savez(OUT/"scaling.npz",sequence_center=sseq[0],sequence_scale=sseq[1],ctx_center=sctx[0],ctx_scale=sctx[1])
    for arm in ("scratch","ssl","frozen","pre"):
        pairs=[predictions[f"{arm}_{s}"] for s in SEEDS]
        predictions[arm]=tuple([np.mean(vals,axis=0) for vals in zip(*[v[j] for v in pairs])] for j in range(2))
    arrays={}
    for name,(ls,ss) in predictions.items():
        for j,table in enumerate(ls):
            arrays[f"{name}_L{j}"]=table if j==0 else monotone_excursion(table,ls[0],j==1)
        for j,table in enumerate(ss):
            arrays[f"{name}_E{j}"]=table
    np.savez_compressed(OUT/"probabilities.npz",**arrays)
    meta.iloc[fut][["episode_id","date","split","visit_ns","selected","low","high","width","scale","mid"]].to_parquet(
        OUT/"forecast_index.parquet",index=False)
    np.savez_compressed(OUT/"answers.npz",levels=lev[fut],events=ev[fut])
    audit=dict(seeds=SEEDS,pretrain_epochs=6,epochs=8,device=device,n_generic=len(xpre),
               training_visits=len(tr),evaluation=len(fut),per_seed_seconds=model_times,seconds=round(time.perf_counter()-tic,2),
               horizons=HORIZONS,channels=CHANNELS,ctx=CONTEXT,event_order=EVENTS,
               input_sha256={f:hashlib.file_digest((OUT/f).open("rb"),"sha256").hexdigest()
                             for f in ("origins.parquet","pretrain.npz","visits.npz")})
    (OUT/"learning.json").write_text(json.dumps(audit,indent=2),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(3):
        main()
