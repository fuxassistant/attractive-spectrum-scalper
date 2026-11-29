"""Measure local gradients on shared representation parameters for mature training examples."""
import numpy as np
import pandas as pd
import torch
import train as t


def main():
    t.DEVICE="cpu"
    torch.set_num_threads(1)
    d=t.Archive()
    cfg=t.CONFIGS["core"]
    model,_=t.initialized(d,cfg)
    params=[p for n,p in model.named_parameters() if n.startswith(("input.","mixers.","norms.","final_norm.","local.","body."))]
    results=[]
    for gen in [0,7,14,22,30,38,43]:
        f=d.folds[gen]
        model.load_state_dict(torch.load(t.HERE/"runs/core"/f"gen_{gen:02d}.pt",map_location="cpu",weights_only=True))
        model.eval()  # no dropout noise in the comparison of simultaneous gradients
        stop=f["train_stop"]
        lo=d.folds[gen-1]["train_stop"] if gen else 0
        if stop-lo<32:continue
        for sample in range(4):
            ids=np.sort(np.random.default_rng(331+17*gen+sample).choice(np.arange(lo,stop),min(128,stop-lo),replace=False))
            ix=torch.tensor(ids)
            w=d.weights(ids)
            br,reach,dr,cash=model(*d.view(ix,True))[:4]
            raw=t.risk_loss(dr,d.y_dir[ix],w)
            direction=(raw[0]+2*raw[1]+raw[2])/4
            y=d.y_cash[ix]
            valid=torch.isfinite(y)
            errors=(cash-torch.nan_to_num(y)).square()
            loss_cash=((errors*valid*w[:,None]).sum(0)/(valid*w[:,None]).sum(0).clamp_min(1e-7)).mean()
            terms=dict(direction=direction,reach=.35*t.risk_loss(reach,d.y_reach[ix],w).mean(),
                       break_event=.35*t.risk_loss(br,d.y_break[ix],w),cash=.10*loss_cash)
            grads={name:torch.cat([v.flatten() for v in torch.autograd.grad(value,params,retain_graph=True)])
                   for name,value in terms.items()}
            grads["combined"]=sum(grads.values())
            reference=grads["direction"]
            for name,v in grads.items():
                results.append(dict(generation=gen,week=f["test_start"],sample=sample,term=name,n=len(ids),
                      norm=float(torch.linalg.vector_norm(v)),relative_to_direction=float(v.norm()/reference.norm().clamp_min(1e-10)),
                      cosine_vs_direction=float(torch.dot(v,reference)/(v.norm()*reference.norm()).clamp_min(1e-10))))
    table=pd.DataFrame(results)
    table.to_csv(t.HERE/"gradient_samples.csv",index=False)
    summary=table.groupby("term").agg(samples=("norm","size"),median_norm=("norm","median"),
              median_ratio=("relative_to_direction","median"),median_cos=("cosine_vs_direction","median"),
              conflicting=("cosine_vs_direction",lambda x:int((x<0).sum()))).reset_index()
    summary.to_csv(t.HERE/"gradient_summary.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":main()
