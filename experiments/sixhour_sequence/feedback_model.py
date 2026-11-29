"""Third GRU lane for previously settled shadow hypotheses and matched ablations."""
import argparse
import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from .dataset import OUT,RES
from .evaluate import evaluate_files,summarize
from .feedback_dataset import AGG,COUNTS,TIERS,TOKEN_GEOM
from .paths_model import streams
from .train import EPOCHS,SEEDS,SCORES,Lane,Model,Normalizer,prepare,predict,tensor,train_epochs


MODES=["timing","summary","full","permuted"]


class Extended:
    def __init__(self,base,summary,memory,n):
        self.base=base; self.summary=tensor(summary); self.memory=tensor(memory); self.n=tensor(n)
        self.y=base.y

    def batch(self,idx):
        return (*self.base.batch(idx),self.summary[idx],self.memory[idx],self.n[idx])


class FeedbackModel(nn.Module):
    def __init__(self,data):
        super().__init__()
        self.lane=Lane(data.memory.shape[-1],"gru")
        dimension=data.base.geom.shape[-1]+data.summary.shape[-1]+16
        shape=SimpleNamespace(geom=torch.empty(1,dimension),snap=data.base.snap,renko=data.base.renko,clock=data.base.clock)
        self.market=Model(shape,"gru")

    def forward(self,geom,snap,renko,clock,nr,nc,summary,memory,n):
        h=self.lane(memory,n)
        return self.market(torch.cat([geom,summary,h],dim=1),snap,renko,clock,nr,nc)


def data_for(f,tr,tag):
    base,norm=prepare(f,streams(f),tr)
    obj=np.load(OUT/"feedback_stream.npz")
    if str(obj["ids"])!=hashlib.sha256("\n".join(f.id).encode()).hexdigest():raise ValueError("Mismatched cases")
    summary=obj["summary"];tokens=obj["tokens"];n=obj["count"].astype("int64")
    summary_norm=Normalizer(summary,tr);memory_norm=Normalizer(tokens,tr)
    if tag in ["timing","summary"]:
        tokens[:,:,len(TOKEN_GEOM):]=np.nan
    if tag=="timing":
        for i in range(len(TIERS)):
            start=len(COUNTS)+i*(1+len(AGG))
            summary[:,start+1:start+1+len(AGG)]=np.nan
    if tag=="permuted":
        rng=np.random.default_rng(192403)
        for i,length in enumerate(n):
            if length<2: continue
            values=tokens[i,-length:,len(TOKEN_GEOM):]
            tokens[i,-length:,len(TOKEN_GEOM):]=values[rng.permutation(length)]
    return Extended(base,summary_norm.transform(summary),memory_norm.transform(tokens),n),[*norm,summary_norm,memory_norm]


def train(tag):
    torch.set_num_threads(2)
    f=pd.read_parquet(OUT/"paths.parquet")
    tr=np.flatnonzero(f.split.eq("train"));ix=np.arange(len(f))
    data,norm=data_for(f,tr,tag)
    models=[];probs=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=FeedbackModel(data)
        train_epochs(model,data,tr,EPOCHS,.0015,seed)
        probs.append(predict(model,data,ix));models.append(model.state_dict())
        print(tag,seed,flush=True)
    torch.save(dict(mode=tag,seeds=SEEDS,states=models,normalizers=[(n.center.tolist(),n.scale.tolist()) for n in norm]),
               OUT/("feedback_"+tag+".pt"))
    first=f.n.to_numpy()==1
    records=[]
    for name,raw in [*(zip(map(str,SEEDS),probs)),("ensemble",np.mean(probs,axis=0))]:
        target=f[["id","day","n","signal","split"]].copy()
        for j,col in enumerate(SCORES):
            target[col]=raw[:,j]
            for scope,idx in [("first",tr[first[tr]]),("all",tr)]:
                for q in [.25,.75]:target[f"{scope}_{col}_q{int(q*100)}"]=np.quantile(raw[idx,j],q)
        target["mode"]=tag;target["strategy"]="frozen";target["seed"]=name
        records.append(target[~f.split.eq("train")])
    out=pd.concat(records,ignore_index=True)
    out.to_parquet(OUT/("feedback_"+tag+"_seeds.parquet"),index=False)
    out[out.seed.eq("ensemble")].to_parquet(OUT/("feedback_"+tag+"_pred.parquet"),index=False)


def report():
    f=pd.read_parquet(OUT/"paths.parquet")
    cal=pd.read_csv(RES/"session_poi_profile/sessions.csv")[["day","split"]]
    extra=pd.read_parquet(RES/"sixhour_forward/inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    dates=pd.concat([cal,extra],ignore_index=True)
    evaluate_files([OUT/("feedback_"+tag+"_pred.parquet") for tag in MODES],f,dates,"feedback",f[f.split.eq("train")])
    rows=[]
    for tag in MODES:
        scores=pd.read_parquet(OUT/("feedback_"+tag+"_seeds.parquet"))
        merged=scores[scores.n.eq(1)].merge(f,on=["id","day","n","signal","split"],validate="many_to_one")
        for (name,split),g in merged.groupby(["seed","split"]):
            chosen=g[g.returned.ge(g.first_returned_q25)]
            stat,_,_=summarize(chosen,dates.loc[dates.split.eq(split),"day"],"4")
            rows.append(dict(mode=tag,seed=name,split=split,**stat))
    pd.DataFrame(rows).to_csv(OUT/"feedback_seed_accounts.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("mode",choices=MODES+["report"])
    arg=cli.parse_args().mode
    if arg=="report":report()
    else: train(arg)
