"""Sensitivity curve for recognizing a planted temporal effect in realistic exit-payoff noise."""
import argparse
import json
from pathlib import Path

from . import profit_sequence_model as M
from .profit_sequence_data import DEST,SOURCE
from .profit_sequence_planted import twins
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score


def noise_distribution(source):
    chunks=[]
    # Read one mechanical plan only, within the training period, not February selection or held-out months.
    for f in sorted((source/"days").glob("*.parquet")):
        if f.stem>="2026-02-01":
            break
        from pyarrow import parquet as pq
        names=pq.ParquetFile(f).schema_arrow.names
        if "net_tight" not in names:
            continue
        z=pd.read_parquet(f,columns=["gate_ns","net_hard","net_tight","risk"])
        d=((z.net_tight-z.net_hard)/z.risk)[z.gate_ns.ge(0)].dropna().to_numpy()
        chunks.append(d)
    values=np.concatenate(chunks)
    mask=np.abs(values)>1e-5
    return float(mask.mean()),np.abs(values[mask])


def batch(n,seed,effect,q,noise):
    x,s,truth=twins(n,seed,"joint",True,True)
    truth=truth.numpy().astype(float)*2-1
    rng=np.random.default_rng(seed+7831)
    # Independent payout noise per row even within a twin; session/twin grouping retained in the test split.
    nonzero=rng.random(len(x))<q
    residual=rng.choice(noise,size=len(x))*rng.choice([-1.,1.],size=len(x))
    reward=nonzero*(residual+truth*effect/q)
    return x,s,torch.tensor(reward,dtype=torch.float32),truth


def one(arch,groups,effect,seed,q,noise):
    M.configure(seed,"cpu")
    torch.set_num_threads(1)
    x,s,y,_=batch(groups,seed,effect,q,noise)
    vx,vs,vy,vtruth=batch(600,seed+149,effect,q,noise)
    model=M.TemporalNet(2,4,dict(arch=arch,hidden=24,seconds=60))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.003)
    std=max(float(y.std()),.02)
    for epoch in range(12):
        model.train()
        for ix in torch.randperm(len(x)).split(192):
            estimate=model(x[ix],s[ix])[:,1,0]
            loss=(estimate-y[ix]/std).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
    model.eval()
    with torch.no_grad():
        p=torch.cat([model(vx[i:i+384],vs[i:i+384])[:,1,0] for i in range(0,len(vx),384)]).numpy()*std
    take=p>.02
    expected=take*vtruth*effect
    observed=take*vy.numpy()
    return dict(arch=arch,groups=groups,rows=4*groups,seed=seed,effect_r=effect,nonzero_probability=q,
        true_pattern_auc=roc_auc_score(vtruth,p),coverage=take.mean(),true_expected_per_origin=expected.mean(),
        theoretical_optimum=effect*.5,recovered_fraction=(2*expected.mean()/effect if effect>0 else np.nan),
        noisy_observed_per_origin=observed.mean(),return_mse=float(((p-vy.numpy())**2).mean()))


def run(root,source):
    out=root/"weak_power"
    out.mkdir(exist_ok=True)
    q,noise=noise_distribution(source)
    runs=[]
    # Efficient baseline and sample-size/dependence comparisons. The held-out generator is identical within each seed.
    for seed in [239,677]:
        for groups in [384,1536,4096]:
            for arch in ["cnn","summary","gru"]:
                for effect in [0.,.05,.15,.35]:
                    runs.append((arch,groups,effect,seed))
    records=[]
    for opt in runs:
        path=out/("-".join(str(v) for v in opt)+".json")
        if not path.exists():
            row=one(*opt,q,noise)
            path.write_text(json.dumps(row,indent=2,default=lambda x:x.item()),encoding="utf-8")
            print(opt,"AUC",round(row["true_pattern_auc"],3),"expected",round(row["true_expected_per_origin"],4),flush=True)
        records.append(json.loads(path.read_text()))
        pd.DataFrame(records).to_csv(out/"results.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--source",type=Path,default=SOURCE)
    a=p.parse_args()
    run(a.root,a.source)
