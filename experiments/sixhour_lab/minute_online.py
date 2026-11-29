"""Update the entire scenario encoder in a prequential, matched-step experiment."""
import argparse
from datetime import datetime,timezone
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from .minute_profiles import DEST
from .minute_learning import FIELDS,FORECAST,Net,coordinates,target
from .minute_score import evaluate

ONLINE=DEST/"online"


def rows_from_days(rng,days,offset,n):
    sample=rng.choice(days,size=n,replace=True)
    return rng.integers(offset[sample],offset[sample+1])


def update(model,optimizer,g,s,y,mask,ids):
    pred,_=model(g[ids],s[ids])
    cash=(pred[:,:4]-y[ids,:4]).square()
    hit=nn.functional.binary_cross_entropy_with_logits(pred[:,4:],y[ids,4:],reduction="none")
    available=mask[ids]
    loss=(torch.cat([cash,hit],dim=1)*available).sum()/available.sum().clamp(min=1)
    optimizer.zero_grad();loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(),2.)
    optimizer.step()


def train_online(f,seq,kind,seed,clock,mixed,device,until):
    key=f"online_{kind}_{clock}_{'mixed' if mixed else 'local'}_{seed}"
    if (ONLINE/(key+"_receipt.json")).exists():return True
    pre="2019-01-01"
    base=FORECAST/f"{pre}_{kind}_{seed}_20_14.pt"
    if not base.is_file():return False
    days=pd.DatetimeIndex(pd.to_datetime(sorted(f.day.unique())))
    per=np.searchsorted(days.to_numpy(),pd.to_datetime(f.day).to_numpy())
    offset=np.searchsorted(per,np.arange(len(days)+1))
    cut=days.searchsorted(pre)
    model=Net(kind,20).to(device)
    model.load_state_dict(torch.load(base,weights_only=True,map_location=device))
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.002)
    rng=np.random.default_rng(83101+seed)
    values=target(f)
    y=torch.tensor(np.nan_to_num(values),device=device)
    mask=torch.tensor(np.isfinite(values),device=device)
    g=torch.from_numpy(coordinates(f)).to(device)
    s=torch.from_numpy(np.clip(seq,-10,10)).to(device)
    result=np.full((len(f),8),np.nan,np.float32)
    periods=days if clock=="daily" else days.to_period("W-SUN").start_time
    keys=periods[cut:].unique()
    last=cut
    audit=[]
    for key_ix,date in enumerate(keys):
        if datetime.now(timezone.utc)>=until:return False
        ids=np.flatnonzero((periods==date)&(np.arange(len(days))>=cut))
        first=int(ids[0]);last_day=int(ids[-1])+1
        since=days.searchsorted(days[first]-pd.Timedelta(days=84))
        hist=np.arange(since,first)
        steps=first-last
        model.train()
        for _ in range(steps):
            if mixed:
                indices=np.r_[rows_from_days(rng,hist,offset,192),rows_from_days(rng,np.arange(since),offset,64)]
            else: indices=rows_from_days(rng,hist,offset,256)
            if per[indices].max()>=first:raise ValueError("future minibatch")
            update(model,opt,g,s,y,mask,torch.as_tensor(indices,device=device))
        start,stop=offset[first],offset[last_day]
        with torch.inference_mode():
            model.eval()
            pred,_=model(g[start:stop],s[start:stop])
            pred[:,4:]=torch.sigmoid(pred[:,4:])
            pred=pred.cpu().numpy().reshape(-1,4,2)
            result[start:stop]=np.sort(pred,axis=2).reshape(-1,8)
        audit.append((str(days[first].date()),str(days[first-1].date()),int(steps),len(hist)))
        last=first
    keep=per>=cut
    frame=f.loc[keep,["day","minute","bank"]].copy()
    frame[list(FIELDS)]=result[keep]
    frame.to_parquet(ONLINE/(key+".parquet"),index=False,compression="zstd")
    pd.DataFrame(audit,columns=["first_day","history_stop","steps","recent_days"]).to_csv(ONLINE/(key+"_folds.csv"),index=False)
    (ONLINE/(key+"_receipt.json")).write_text(json.dumps(dict(variant=kind,seed=seed,
        strategy=clock,rehearsal=mixed,source=str(base),steps=sum(r[2] for r in audit),
        origin_count=len(audit),done=datetime.now(timezone.utc).isoformat()),indent=2))
    print(key,len(audit),flush=True)
    return True


def ensembles():
    groups={}
    for p in sorted(ONLINE.glob("*_receipt.json")):
        base=p.name.removesuffix("_receipt.json")
        groups.setdefault(base.rsplit("_",1)[0],[]).append(ONLINE/(base+".parquet"))
    for key,paths in groups.items():
        if len(paths)!=3:continue
        frames=[pd.read_parquet(p) for p in paths]
        out=frames[0].copy()
        assert all(out[["day","bank","minute"]].equals(x[["day","bank","minute"]]) for x in frames)
        out[list(FIELDS)]=np.mean([x[list(FIELDS)].to_numpy() for x in frames],axis=0)
        evaluate(key+"_ensemble3",out,True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    ONLINE.mkdir(exist_ok=True)
    if args.score_only:
        ensembles()
    else:
        f=pd.read_parquet(DEST/"profiles.parquet"); seq=np.load(DEST/"sequence.npy",mmap_mode="r")
        dt=datetime.fromisoformat(args.until)
        device="cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            for mixed in (False,True):
                for kind in ("gru","geometry","set"):
                    for clock in ("daily","weekly"):
                        for seed in (41,137,389):
                            if datetime.now(timezone.utc)>=dt:break
                            train_online(f,seq,kind,seed,clock,mixed,device,dt)
                        ensembles()
