"""Small independent gradient checks with a causal synthetic target and real memorization."""
from dataclasses import replace
import json
import numpy as np
import torch
import train as t
from analysis import metrics


def score(data,m,idx,cfg,truth):
    m.eval()
    with torch.no_grad():
        parts=[]
        for j in range(0,len(idx),128):
            chosen=torch.as_tensor(idx[j:j+128])
            parts.append(m(*data.view(chosen,cfg.with_risk))[2][:,1].sigmoid().cpu().numpy())
    return metrics(truth[idx],np.concatenate(parts))


def main():
    t.DEVICE="cpu"
    t.DATA=t.DATA/"initial"
    torch.set_num_threads(1)
    d=t.Archive()
    cfg=replace(t.base,with_risk=False,dropout=0,grad="direction",lr=.002)
    train=np.arange(d.inner_stop)
    val=np.arange(d.inner_stop,d.folds[0]["train_stop"])
    actual=d.y_dir.clone()
    y_real=actual[:,1].numpy()
    seq=d.seq.numpy()
    keep=seq[:,-4:,-2].sum(1)==4
    # Deliberately synthetic, fully known at decision time. Uses price and trade flow
    # only from the last four observed minutes and can be independently reconstructed.
    score_synth=seq[:,-2:,0].mean(1)-seq[:,-4:-2,0].mean(1)+.35*seq[:,-1,5]
    cut=float(np.median(score_synth[train[keep[train]]]))
    y_synth=np.where(keep,(score_synth>cut).astype(float),np.nan).astype(np.float32)
    d.y_dir=torch.tensor(np.repeat(y_synth[:,None],3,axis=1))
    m,opt=t.initialized(d,cfg)
    synthetic=[]
    use=train[keep[train]]
    weights=d.weights(use)
    for e in range(10):
        t.train_epoch(d,m,opt,use,weights,cfg,0,e,10)
        synthetic.append(score(d,m,val,cfg,y_synth))
    # Test whether a model that fails on real future directions can fit a small real batch.
    d.y_dir=actual
    finite=train[np.isfinite(y_real[train])]
    unique=d.meta.iloc[finite].drop_duplicates("signal_ns").index.to_numpy()
    ids=np.sort(np.random.default_rng(91234).choice(unique,size=128,replace=False))
    w=torch.ones(len(ids))
    m,opt=t.initialized(d,cfg)
    overfit=[]
    for e in range(150):
        t.train_epoch(d,m,opt,ids,w,cfg,0,e,150)
        if e in [0,9,49,99,149]:
            overfit.append(dict(epoch=e+1,train=score(d,m,ids,cfg,y_real),validation=score(d,m,val,cfg,y_real)))
    result=dict(synthetic_formula="mean last 2 normalized oriented moves minus mean preceding 2, plus .35 last oriented aggressor; threshold=training median",
                synthetic_threshold=cut,synthetic_train=len(use),synthetic_validation_by_epoch=synthetic,
                real_tiny_train=overfit,seed=cfg.seed)
    (t.HERE/"learnability.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("synthetic",synthetic[-1],"real training and held-out",overfit[-1])


if __name__=="__main__":main()
