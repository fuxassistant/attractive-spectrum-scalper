"""Same exact inputs and mature weekly origins for a frozen Oct and four-generation lag."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from analysis import metrics,block_intervals
from train import Archive, CONFIGS, REPRESENTATIONS, DEVICE, HERE, initialized,predict


@torch.no_grad()
def auxiliary_quality(data,model,lo,hi,cfg):
    rows=[]
    channels=[0,1,5,4]
    for start in range(lo,hi,192):
        ids=torch.arange(start,min(start+192,hi),device=DEVICE)
        seq,local,risk=data.view(ids,True)
        prediction=model(seq,local,risk)[-1]
        y=seq[:,1:,channels].clamp(-4,4)
        support=(seq[:,:-1,-2:-1]>.5)&(seq[:,1:,-2:-1]>.5)
        true=support&(seq[:,1:,[8+c for c in channels]]>.5)
        past=support&(seq[:,:-1,[8+c for c in channels]]>.5)
        keep=true&past
        carry=seq[:,:-1,channels].clamp(-4,4)
        names=["delta","range","flow","contracts_per_dollar"]
        for j,name in enumerate(names):
            mask=keep[...,j]
            a=y[...,j][mask]
            rows.append(dict(feature=name,n=len(a),model_abs=(prediction[...,j][mask]-a).abs().sum().item(),
                             carry_abs=(carry[...,j][mask]-a).abs().sum().item(),
                             train_median_abs=a.abs().sum().item()))
    return pd.DataFrame(rows).groupby("feature",as_index=False).sum()


def main():
    torch.set_num_threads(2)
    d=Archive()
    core=CONFIGS["core"]
    model,_=initialized(d,core)
    has_ssl=(HERE/"runs/ssl/predictions.parquet").is_file()
    if has_ssl:
        ssl_cfg=REPRESENTATIONS["ssl"]
        ssl,_=initialized(d,ssl_cfg)
    rows=[];aux=[]
    for i,fold in enumerate(d.folds):
        lo,hi=fold["test_start_idx"],fold["test_stop"]
        for name,generation in [("current",i),("frozen_oct",0),("lag4",max(0,i-4))]:
            model.load_state_dict(torch.load(HERE/"runs/core"/f"gen_{generation:02d}.pt",map_location=DEVICE,weights_only=True))
            f=predict(d,model,lo,hi,core)
            f["fold_id"]=i; f["fold"]=fold["test_start"];f["variant"]="mamba_age_"+name
            rows.append(f)
        if has_ssl:
            ssl.load_state_dict(torch.load(HERE/"runs/ssl"/f"gen_{i:02d}.pt",map_location=DEVICE,weights_only=True))
            ssl.eval()
            a=auxiliary_quality(d,ssl,lo,hi,ssl_cfg).assign(fold_id=i)
            aux.append(a)
    if aux:
        byweek=pd.concat(aux)
        byweek.to_csv(HERE/"ssl_reconstruction_weeks.csv",index=False)
        sums=byweek.drop(columns=["fold_id"]).groupby("feature",as_index=False).sum()
        for key in ["model","carry","train_median"]: sums[key+"_mae"]=sums[key+"_abs"]/sums.n
        sums.to_csv(HERE/"ssl_reconstruction.csv",index=False)
    data=pd.concat(rows,ignore_index=True)
    baseline=pd.read_parquet(HERE/"runs/core/predictions.parquet")
    current=data[data.variant.eq("mamba_age_current")]
    np.testing.assert_array_equal(current.origin_id.to_numpy(),baseline.origin_id.to_numpy())
    for field in ["p_break","p_reach","p_follow","ev_follow","ev_invert"]:
        np.testing.assert_allclose(current[field],baseline[field],rtol=1e-5,atol=5e-6)
    data.to_parquet(HERE/"generation_age_predictions.parquet",index=False)
    truth=pd.DataFrame(dict(origin_id=d.origin_ids,reach=d.y_reach[:,1].cpu().numpy(),
                         dir=d.y_dir[:,1].cpu().numpy(),bow=d.y_break.cpu().numpy()))
    data=data.merge(truth,on="origin_id",validate="many_to_one")
    weeks=[]
    for (variant,fold),g in data.groupby(["variant","fold_id"]):
        out=dict(variant=variant,fold_id=fold)
        for k,v in [("dir","p_follow"),("reach","p_reach"),("bow","p_break")]:
            m=metrics(g[k].to_numpy(),g[v].to_numpy())
            for key in ["ll","auc","brier"]:out[k+"_"+key]=m[key]
        weeks.append(out)
    w=pd.DataFrame(weeks)
    w.to_csv(HERE/"generation_age_weeks.csv",index=False)
    summaries=[]
    ref=w[w.variant.eq("mamba_age_current")].set_index("fold_id")
    for name,g in w.groupby("variant"):
        a=g.set_index("fold_id")
        row=dict(variant=name)
        for k in ["dir","reach","bow"]:
            delta=a[k+"_ll"]-ref[k+"_ll"]
            low,high=block_intervals(delta)
            row.update({k+"_ll":a[k+"_ll"].mean(),k+"_auc":a[k+"_auc"].mean(),
                        k+"_ll_delta":delta.mean(),k+"_ll_lo":low,k+"_ll_hi":high})
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(HERE/"generation_age.csv",index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__=="__main__":main()
