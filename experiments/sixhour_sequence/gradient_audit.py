"""Measure task loss concentration and shared-backbone gradient alignment."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .dataset import OUT
from .train import TARGETS
from .transfer import bundle_model


def loss_cells(pred,y):
    known=torch.nan_to_num(y)
    binary=F.binary_cross_entropy_with_logits(pred[:,:3],known[:,:3],reduction="none")
    return torch.cat((binary,(pred[:,3:]-known[:,3:])**2),axis=1)


def run():
    torch.set_num_threads(2)
    f=pd.read_parquet(OUT/"rows.parquet")
    models,data=bundle_model(OUT/"gru.pt",f,np.load(OUT/"streams.npz"))
    loss_rows=[];pair_rows=[];norms=[]
    # Distinct ensemble initializations retain different gradients; report each.
    for seed,model in zip([137,269,389],models):
        backbone=[p for name,p in model.named_parameters() if not name.startswith("head.5.")]
        rng=np.random.default_rng(317)
        for split in ["train","cal","test"]:
            for scope,mask in [("all",np.ones(len(f),bool)),("first",f.n.eq(1).to_numpy())]:
                idx=np.flatnonzero(mask&f.split.eq(split));bucket=[]
                with torch.no_grad():
                    for start in range(0,len(idx),256):
                        sel=idx[start:start+256]
                        e=loss_cells(model(*data.batch(sel)),data.y[sel])
                        e[~torch.isfinite(data.y[sel])]=torch.nan
                        bucket.append(e.numpy())
                err=np.concatenate(bucket)
                for j,label in enumerate(TARGETS):
                    vals=np.sort(err[np.isfinite(err[:,j]),j])
                    loss_rows.append(dict(seed=seed,scope=scope,split=split,head=label,n=len(vals),mean=vals.mean(),
                        top1_share=vals[-max(1,int(np.ceil(.01*len(vals)))):].sum()/vals.sum(),
                        top5_share=vals[-max(1,int(np.ceil(.05*len(vals)))):].sum()/vals.sum()))
                # One optimizer batch sees a mix of candidates with different payoff tails.
                for draw in range(12):
                    sel=rng.choice(idx,min(128,len(idx)),replace=False)
                    y=data.y[sel]
                    e=loss_cells(model(*data.batch(sel)),y)
                    grads=[]
                    for j,head in enumerate(TARGETS):
                        valid=torch.isfinite(y[:,j])
                        loss=e[valid,j].mean()
                        grad=torch.autograd.grad(loss,backbone,retain_graph=(j+1<len(TARGETS)))
                        flat=torch.cat([v.flatten() for v in grad])
                        grads.append(flat)
                    arr=torch.stack(grads)
                    length=arr.norm(dim=1)
                    a=arr/length[:,None].clamp_min(1e-12)
                    cos=(a@a.T).detach().numpy()
                    for j,head in enumerate(TARGETS):
                        norms.append(dict(seed=seed,scope=scope,split=split,draw=draw,head=head,
                                          gradient_norm=float(length[j]),norm_share=float(length[j]/length.sum())))
                        for k in range(j+1,len(TARGETS)):
                            pair_rows.append(dict(seed=seed,scope=scope,split=split,draw=draw,head=head,
                                                  other=TARGETS[k],cos=float(cos[j,k])))
    pd.DataFrame(norms).to_csv(OUT/"gradient_norms.csv",index=False)
    pd.DataFrame(pair_rows).to_csv(OUT/"gradient_alignment.csv",index=False)
    pd.DataFrame(loss_rows).to_csv(OUT/"loss_concentration.csv",index=False)


if __name__=="__main__":run()
