"""Matched accelerator cohort: target lifetime and sampling population on the same weeks."""
import argparse
import json
import os
import time
from dataclasses import replace
from datetime import datetime,timezone

import numpy as np
import pandas as pd
import torch

from aligned_teacher import labels
from collect import auc
from network import BASE
from train import Data,EPOCHS,HERE,SEED,binary_loss,cut,fit_one,predict,MarketLSTM


def summarize(preds,prefix="execution_cohort",ref="physical_balanced",alternatives=("physical_flat","live_balanced")):
    rows=[]
    groups=["date","scale","family","session_bucket","side"]
    for (source,wk),g in preds.groupby(["model","fold"]):
        r=dict(model=source,fold=wk,n=len(g))
        for target,score in [("physical_reach","p_reach"),("live_reach","p_reach"),("live_side","p_follow"),
                              ("physical_side","p_follow"),("y_break","p_break"),("cash_side","p_follow")]:
            y,p=g[target].to_numpy(),g[score].to_numpy()
            r[target+"_n"]=np.isfinite(y).sum();r[target+"_ll"]=binary_loss(y,p)
            r[target+"_auc"]=auc(y,p)
            r[target+"_brier"]=np.nanmean((y-p)**2)
        r["common"]=g.common.sum()
        z=g[g.common&g.follow.notna()&g.opp.notna()].copy()
        z["cash"]=np.where(z.action.eq(0),0,np.where(z.action.gt(0),z.follow,z.opp))
        rate=z.assign(f=z.action.eq(1),i=z.action.eq(-1)).groupby(groups)[["f","i"]].transform("mean")
        z["matched_random"]=rate.f*z.follow+rate.i*z.opp
        r.update(known_slots=len(z),all_admitted=g[g.common].action.ne(0).sum(),known_admitted=z.action.ne(0).sum(),
            net=z.cash.sum(),always=np.where(z.p_follow.ge(.5),z.follow,z.opp).sum(),
            matched_random=z.matched_random.sum(),gross_gain=z.cash.clip(lower=0).sum(),
            gross_loss=-z.cash.clip(upper=0).sum(),usual_follow=z.follow.sum(),usual_inverse=z.opp.sum())
        rows.append(r)
    weeks=pd.DataFrame(rows)
    weeks.to_csv(HERE/(prefix+"_weekly.csv"),index=False)
    from paired import ci
    total=[]
    for name,g in preds.groupby("model"):
        w=weeks[weeks.model.eq(name)]
        r=dict(model=name,weeks=len(w),known_slots=w.known_slots.sum(),active=w.all_admitted.sum(),
               known_active=w.known_admitted.sum(),net=w.net.sum(),always=w.always.sum(),random=w.matched_random.sum(),
               positive_weeks=w.net.gt(0).sum(),net_ex_best=w.net.sum()-w.net.max())
        lo,hi=ci((w.net-w.matched_random).to_numpy())
        r.update(gap_lo=lo,gap_hi=hi)
        for target,score in [("physical_reach","p_reach"),("live_reach","p_reach"),("live_side","p_follow"),
                              ("physical_side","p_follow"),("y_break","p_break"),("cash_side","p_follow")]:
            y,p=g[target].to_numpy(),g[score].to_numpy()
            r[target+"_n"]=np.isfinite(y).sum();r[target+"_ll"]=binary_loss(y,p);r[target+"_auc"]=auc(y,p)
        total.append(r)
    pd.DataFrame(total).to_csv(HERE/(prefix+"_summary.csv"),index=False)
    comparisons=[]
    reference=ref
    for other in alternatives:
        for metric in ["net","always","matched_random","live_side_ll","live_reach_ll","cash_side_ll"]:
            table=weeks.pivot(index="fold",columns="model",values=metric).dropna()
            if other not in table or reference not in table:continue
            positive=table[other]-table[reference]
            divisor=1
            counts=None
            if metric.endswith("_ll"):
                n=weeks[weeks.model.eq(reference)].set_index("fold")[metric.removesuffix("_ll")+"_n"].reindex(table.index)
                positive=positive*n
                divisor=n.sum()
                counts=n.to_numpy()
            lo,hi=ci(positive.to_numpy(),counts=counts)
            comparisons.append(dict(left=other,right=reference,metric=metric,weeks=len(positive),delta=positive.sum()/divisor,
                interval_lo=lo,interval_hi=hi))
    pd.DataFrame(comparisons).to_csv(HERE/(prefix+"_paired.csv"),index=False)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    ap.add_argument("--limit",type=int,default=99)
    ap.add_argument("--completed-only",action="store_true")
    args=ap.parse_args()
    if args.device=="cuda":
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        assert torch.cuda.is_available()
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    data=Data()
    original=[v.clone() for v in data.targets]; original_values=data.exp_labels.copy()
    reach,side,orig_dir=labels(data)
    aligned=[v.clone() for v in data.targets]; aligned_values=data.exp_labels.copy()
    ledger=pd.read_parquet(HERE.parent/"evaluation/ledger.parquet").set_index("origin_id")
    settings=[("physical_balanced",False,False),("physical_flat",True,False),("live_balanced",False,True)]
    previous_base=None;previous_raw={};previous_fold=None
    rows=[];replays=[]
    for fold in [data.inner,*data.folds[:args.limit]]:
        start,stop=fold["test_start_idx"],fold["test_stop"]
        receipt={};done={};stage=[]
        if args.completed_only and any(not (HERE/"runs"/("cohort_"+args.device+"_"+s[0])/fold["tag"]/"receipt.json").is_file() for s in settings):
            break
        for tag,flat,live in settings:
            if not args.completed_only and time.time()>datetime(2026,11,24,8,36,tzinfo=timezone.utc).timestamp():break
            name="cohort_"+args.device+"_"+tag
            recipe=replace(BASE,name=name,flat_weight=flat)
            data.targets=aligned if live else original
            data.exp_labels=aligned_values if live else original_values
            rec=fit_one(data,recipe,fold,previous_base,SEED,args.device)
            receipt[tag]=rec
            path=HERE/"runs"/name/fold["tag"]
            with np.load(path/"outputs.npz") as arr:
                forecasts=arr["probs"].copy()
                assert np.array_equal(arr["origin_id"],data.ids[start:stop])
            done[tag]=forecasts
            if previous_base is None:continue
            assert rec["epoch"]==receipt["physical_balanced"]["epoch"]
            e=EPOCHS.index(rec["epoch"])
            cal=previous_raw[tag][e].copy();cal[:,5]=.5+cal[:,2]*(cal[:,5]-.5)
            va,vb=previous_fold["test_start_idx"],previous_fold["test_stop"]
            gap=cut(cal,original_values[va:vb])
            p=forecasts[e]
            score=.5+p[:,2]*(p[:,5]-.5)
            action=np.where(abs(score-.5)>=gap,np.where(score>=.5,1,-1),0)
            g=ledger.loc[data.ids[start:stop],["date","scale","family","session_bucket","side","follow","opp","common"]].reset_index()
            g["model"]=tag;g["fold"]=fold["tag"];g["epoch"]=rec["epoch"];g["threshold"]=gap;g["action"]=action
            g["p_break"]=p[:,0];g["p_reach"]=p[:,2];g["p_follow"]=p[:,5];g["ev_follow"]=p[:,-2];g["ev_invert"]=p[:,-1]
            g["physical_reach"]=original_values[start:stop,2];g["physical_side"]=original_values[start:stop,5]
            g["live_reach"]=reach[start:stop,1];g["live_side"]=side[start:stop,1]
            g["y_break"]=original_values[start:stop,0]
            netdiff=g.follow-g.opp;g["cash_side"]=np.where(netdiff.abs()>1e-6,netdiff>0,np.nan)
            stage.append(g)
            if fold["fold_id"] in [0,14,29,43]:
                weights=torch.load(path/"weights.pt",map_location=args.device,weights_only=True)
                net=MarketLSTM(weights["seq_size"],weights["static_size"],recipe).to(args.device);net.load_state_dict(weights["state"])
                s,x=data.normalized(fold,start=start,end=stop)
                exact=predict(net,s.to(args.device),x.to(args.device),data.p[start:stop].to(args.device),0,stop-start,data.scale[start:stop])
                delta=np.max(abs(exact-p))
                np.testing.assert_allclose(exact,p,atol=1e-5,rtol=2e-5)
                replays.append(dict(model=tag,fold=fold["tag"],n=len(p),max_delta=float(delta)))
        if len(done)<len(settings):break
        rows.extend(stage)
        if rows and (fold["fold_id"] in [0,14,29,43] or (fold["fold_id"]+1)%10==0):
            current=pd.concat(rows,ignore_index=True)
            current.to_parquet(HERE/"execution_cohort.parquet",index=False)
            summarize(current)
        previous_raw=done;previous_base=receipt["physical_balanced"];previous_fold=fold
    if rows:
        current=pd.concat(rows,ignore_index=True)
        current.to_parquet(HERE/"execution_cohort.parquet",index=False)
        summarize(current)
    stamp=dict(device=args.device,device_name=torch.cuda.get_device_name(0) if args.device=="cuda" else "cpu",
               folds=len(rows)//len(settings),matched=len(rows),reproduction=replays)
    (HERE/"execution_cohort_receipt.json").write_text(json.dumps(stamp,indent=2))


if __name__=="__main__":main()
