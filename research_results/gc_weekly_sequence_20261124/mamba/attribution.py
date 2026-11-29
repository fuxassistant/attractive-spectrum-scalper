"""Frozen model input interventions on the same weekly out-of-time origins."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from analysis import metrics, block_intervals
from train import Archive, CONFIGS, DATA, DEVICE, HERE, initialized


@torch.no_grad()
def treatments(data, model, lo, hi, static_fields):
    out=[]
    for start in range(lo,hi,192):
        ids=torch.arange(start,min(hi,start+192),device=DEVICE)
        seq,local,risk=data.view(ids,True)
        size=seq.shape[1]
        time=torch.arange(size,device=DEVICE)[None,:].expand(len(ids),-1)
        present=seq[..., -2]>.5
        # Reverse only observed values. Preserve absolute minute ages, support and hole positions.
        ordered=time.masked_fill(~present,size).sort(-1).values
        rank=(present.long().sum(1,keepdim=True)-present.long().cumsum(1)).clamp(0,size-1)
        opposite=ordered.gather(1,rank).clamp(0,size-1)
        reverse=seq.clone()
        values=seq[:,:,:-2]
        reverse[:,:,:-2]=torch.where(present[...,None],values.gather(1,opposite[...,None].expand_as(values)),values)
        edits={"real":(seq,local,risk),"reverse_observed":(reverse,local,risk),
               "detach_break_value":(seq,local,torch.zeros_like(risk))}
        for group, minute_cols, terms in [
            ("without_volume_effort",[3,4,5,7],("contract","effort","flow","volume","aggressor")),
            ("without_vwap",[6],("vwap",)),
            ("without_clock",[],("c_",)),
        ]:
            temporal=seq.clone()
            static=local.clone()
            for c in minute_cols:
                temporal[...,c]=0
                temporal[...,c+8]=0
            cols=[i for i,name in enumerate(static_fields) if any(t in name for t in terms)]
            static[:,cols]=0
            static[:,[i+len(static_fields) for i in cols]]=0
            edits[group]=(temporal,static,risk)
        for label,args in edits.items():
            br,reach,dr,cash=model(*args)
            arr=torch.stack([dr[:,1].sigmoid(),reach[:,1].sigmoid(),br.sigmoid()],dim=-1).cpu().numpy()
            out.append(pd.DataFrame(dict(origin_id=data.origin_ids[start:start+len(ids)],treatment=label,
                              p_follow=arr[:,0],p_reach=arr[:,1],p_break=arr[:,2])))
    return pd.concat(out,ignore_index=True)


def main():
    torch.set_num_threads(2)
    d=Archive()
    cfg=CONFIGS["core"]
    model,_=initialized(d,cfg)
    schema=json.loads((DATA/"schema.json").read_text(encoding="utf-8"))
    outputs=[]
    for i,fold in enumerate(d.folds):
        model.load_state_dict(torch.load(HERE/"runs/core"/f"gen_{i:02d}.pt",map_location=DEVICE,weights_only=True))
        model.eval()
        f=treatments(d,model,fold["test_start_idx"],fold["test_stop"],schema["static_names"])
        f["fold_id"]=i
        outputs.append(f)
    data=pd.concat(outputs,ignore_index=True)
    base=pd.read_parquet(HERE/"runs/core/predictions.parquet")
    check=data[data.treatment.eq("real")].merge(base,on="origin_id",suffixes=("_replay","_original"),validate="one_to_one")
    for name in ["p_break","p_reach","p_follow"]:
        np.testing.assert_allclose(check[name+"_replay"],check[name+"_original"],rtol=1e-5,atol=3e-6)
    lookup=pd.DataFrame(dict(origin_id=d.origin_ids,true_dir=d.y_dir[:,1].cpu().numpy(),
                             true_reach=d.y_reach[:,1].cpu().numpy(),true_break=d.y_break.cpu().numpy()))
    data=data.merge(lookup,on="origin_id",validate="many_to_one")
    data.to_parquet(HERE/"frozen_interventions.parquet",index=False)
    rows=[]
    for (group,fold),g in data.groupby(["treatment","fold_id"]):
        row=dict(treatment=group,fold_id=fold)
        for truth,pred in [("dir","follow"),("reach","reach"),("break","break")]:
            m=metrics(g["true_"+truth].to_numpy(),g["p_"+pred].to_numpy())
            for k,v in m.items():row[truth+"_"+k]=v
        rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(HERE/"intervention_weeks.csv",index=False)
    actual=table[table.treatment.eq("real")].set_index("fold_id")
    summary=[]
    for group,g in table.groupby("treatment"):
        local=g.set_index("fold_id")
        r=dict(treatment=group)
        for target in ["dir","reach","break"]:
            delta=local[target+"_ll"]-actual[target+"_ll"]
            l,h=block_intervals(delta)
            r.update({target+"_weekly_ll":local[target+"_ll"].mean(),
                      target+"_delta_ll":delta.mean(),target+"_delta_low":l,target+"_delta_high":h})
        summary.append(r)
    pd.DataFrame(summary).to_csv(HERE/"interventions.csv",index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=="__main__": main()
