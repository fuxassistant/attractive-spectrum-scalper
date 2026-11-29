"""Predict the first material price move while the original position can still own it."""
from dataclasses import replace
import argparse
import json

import numpy as np
import pandas as pd
import torch

from collect import auc
from network import BASE
from train import DATA, Data, EPOCHS, HERE, SEED, binary_loss, cut, fit_one


def labels(data):
    p=pd.read_parquet(HERE.parents[1]/"gc_break_risk_20261124/data/paths.parquet").set_index("origin_id").loc[data.ids]
    old_dir=data.targets[2].numpy().copy()
    valid=p.exit_base_ns.ge(0).to_numpy()
    assert (p.entry_ns>p.signal_ns).all()
    assert (p.loc[valid,"exit_base_ns"]>=p.loc[valid,"entry_ns"]).all()
    reach=np.full_like(old_dir,np.nan);direction=reach.copy()
    check=[]
    for j,h in enumerate([5,15,30]):
        up=p[f"first_up4_{h}_ns"].to_numpy()
        down=p[f"first_dn4_{h}_ns"].to_numpy()
        high=np.iinfo(np.int64).max
        hit=np.minimum(np.where(up>0,up,high),np.where(down>0,down,high))
        cutoff=np.minimum(p.entry_ns.to_numpy()+60*h*10**9,p.exit_base_ns.to_numpy())
        supported=valid & (p.support_end_ns.to_numpy()>=cutoff)
        assert np.all(supported[valid])
        live_hit=supported&(hit<=cutoff)
        reach[supported,j]=live_hit[supported]
        direction[live_hit,j]=old_dir[live_hit,j]
        assert np.isfinite(direction[live_hit,j]).all()
        assert np.all(hit[live_hit]>=p.entry_ns.to_numpy()[live_hit])
        check.append(dict(horizon_min=h,rows=len(p),known_original_close=int(valid.sum()),known_no_hit_to_cutoff=int((supported&~live_hit).sum()),
            reached_before_cutoff=int(live_hit.sum()),observed_first_after_exit=int(np.sum(supported&(hit<high)&(hit>p.exit_base_ns.to_numpy()))),
            cash_unknown_entire_label_masked=int(np.sum(~valid)),
            maximum_label_lag_s=float(np.max((np.where(live_hit,hit,cutoff)[supported]-p.entry_ns.to_numpy()[supported])/1e9))))
    assert not np.any(np.nan_to_num(reach[:,1])>np.nan_to_num(data.targets[1][:,1].numpy()))
    data.targets[1]=torch.from_numpy(reach)
    data.targets[2]=torch.from_numpy(direction)
    data.exp_labels[:,1:4]=reach;data.exp_labels[:,4:7]=direction
    (HERE/"aligned_label_checks.json").write_text(json.dumps(check,indent=2))
    return reach,direction,old_dir


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--fold-ids",nargs="+",type=int,default=[0,14,29,43])
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    data=Data()
    reach,direction,old_dir=labels(data)
    recipe=replace(BASE,name="before_actual_exit")
    ledger=pd.read_parquet(HERE.parent/"evaluation/ledger.parquet").set_index("origin_id")
    out=[]; all_predictions=[]
    for i in args.fold_ids:
        f=data.folds[i]
        v=data.inner if i==0 else data.folds[i-1]
        previous=None
        if i:
            prior=data.inner if i==1 else data.folds[i-2]
            previous=json.loads((HERE/"runs"/"base"/prior["tag"]/"receipt.json").read_text())
        fit_one(data,recipe,v,previous,SEED)
        baseval=json.loads((HERE/"runs"/"base"/v["tag"]/"receipt.json").read_text())
        actual=fit_one(data,recipe,f,baseval,SEED)
        ep=EPOCHS.index(actual["epoch"])
        assert actual["epoch"]==json.loads((HERE/"runs/base"/f["tag"]/"receipt.json").read_text())["epoch"]
        start,stop=f["test_start_idx"],f["test_stop"]
        a,b=v["test_start_idx"],v["test_stop"]
        loc=data.ids[start:stop]
        book=ledger.loc[loc]
        cash=data.exp_labels[start:stop,-2:]
        cdiff=cash[:,0]-cash[:,1]
        cash_side=np.where(abs(cdiff)>1.e-6,cdiff>0,np.nan)
        for name in ["base",recipe.name]:
            def pred(fold):
                with np.load(HERE/"runs"/name/fold["tag"]/"outputs.npz") as table:
                    return table["probs"][ep]
            cal=pred(v);p=pred(f)
            # Sign and confidence are chosen on every point before its future is known.
            cal_score=cal.copy()
            cal_score[:,5]=.5+cal[:,2]*(cal[:,5]-.5)
            gap=cut(cal_score,data.exp_labels[a:b])
            score=.5+p[:,2]*(p[:,5]-.5)
            gate=np.where(abs(score-.5)>=gap,np.where(score>=.5,1,-1),0)
            sign=np.where(p[:,5]>=.5,1,-1)
            actions=np.where(gate==0,0,np.where(gate>0,cash[:,0],cash[:,1]))
            always=np.where(sign>0,cash[:,0],cash[:,1])
            full=book.common.to_numpy(bool)
            money=full & np.isfinite(cash).all(axis=1)
            org=book.iloc[np.flatnonzero(money)][["date","scale","family","session_bucket","side"]].copy()
            cols=list(org)
            freq=org.assign(follow_rate=gate[money]==1,invert_rate=gate[money]==-1).groupby(cols)[["follow_rate","invert_rate"]].transform("mean")
            matched_null=freq.follow_rate.to_numpy()*cash[money,0]+freq.invert_rate.to_numpy()*cash[money,1]
            y=direction[start:stop,1];r=reach[start:stop,1]
            out.append(dict(fold=f["tag"],recipe=name,epoch=actual["epoch"],previous_validation=v["tag"],
                candidates=len(p),known_reach=np.isfinite(r).sum(),ever_hit_before_exit=np.isfinite(y).sum(),
                reach_mean=np.nanmean(r),p_reach_mean=p[:,2].mean(),reach_auc=auc(r,p[:,2]),reach_ll=binary_loss(r,p[:,2]),
                conditional_dir_auc=auc(y,p[:,5]),conditional_dir_ll=binary_loss(y,p[:,5]),
                original_side_auc=auc(old_dir[start:stop,1],p[:,5]),cash_side_auc=auc(cash_side,p[:,5]),
                cash_side_ll=binary_loss(cash_side,p[:,5]),active_original_queue=full.sum(),known_cash_slots=money.sum(),
                confidence_gap=gap,active=int((full&(gate!=0)).sum()),unknown_active=int((full&(gate!=0)&~money).sum()),
                policy_cash=actions[money].sum(),matched_random=matched_null.sum(),always_sign_cash=always[money].sum(),native_follow=cash[money,0].sum(),
                native_invert=cash[money,1].sum()))
            all_predictions.append(pd.DataFrame(dict(origin_id=loc,fold=f["tag"],recipe=name,reach=p[:,2],p_follow=p[:,5],
                actual_live_reach=r,actual_live_side=y,original_side=old_dir[start:stop,1],cash_side=cash_side,
                value_follow=cash[:,0],value_invert=cash[:,1],p_positive_follow=p[:,-2]>0,action=gate,common=full)))
        pd.DataFrame(out).to_csv(HERE/"aligned_teacher.csv",index=False)
        pd.concat(all_predictions,ignore_index=True).to_parquet(HERE/"aligned_teacher.parquet",index=False)


if __name__=="__main__": main()
