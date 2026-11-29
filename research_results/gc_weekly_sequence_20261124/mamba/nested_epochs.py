"""Choose each generation's training duration using only the previous mature calendar."""
import copy
import argparse
from dataclasses import asdict, replace
import json
import msvcrt
import time
import numpy as np
import pandas as pd
import torch
import train as t


def snapshot(model,opt):
    return (copy.deepcopy(model.state_dict()),copy.deepcopy(opt.state_dict()),torch.get_rng_state(),
            torch.cuda.get_rng_state() if t.DEVICE=="cuda" else None)


def restore(model,opt,saved):
    model.load_state_dict(saved[0])
    opt.load_state_dict(copy.deepcopy(saved[1]))
    torch.set_rng_state(saved[2])
    if t.DEVICE=="cuda":torch.cuda.set_rng_state(saved[3])


def select(data,model,opt,lo,hi,cfg,fold):
    if lo==0:
        boundary=data.inner_stop
        counts=[1,2,3,4,5,6,7,8]
    else:
        days=data.meta.date.iloc[lo:hi].unique()
        if len(days)<2:return 3,[]
        validation_days=2 if len(days)>=4 else 1
        validation_date=days[-validation_days]
        boundary=lo+np.flatnonzero(data.meta.date.iloc[lo:hi].to_numpy()>=validation_date)[0]
        counts=[1,2,3,5]
    n=int(data.y_dir[boundary:hi,1].isfinite().sum())
    if n<40:return (8 if lo==0 else 3),[]
    # Bound every possible target by its latest 30-minute diagnostic deadline.
    valid_clock=int(data.meta.signal_ns.iat[boundary])-31*60*10**9
    ts=data.meta.signal_ns.to_numpy()
    mature=min(boundary,int(np.searchsorted(ts,valid_clock,side="left")))
    if mature<=lo:return (8 if lo==0 else 3),[]
    probe=t.weekly_sample(lo,mature,cfg,fold)
    weight=t.weekly_weights(data,probe,lo,cfg)
    saved=snapshot(model,opt)
    trials=[]
    for epoch in range(max(counts)):
        t.train_epoch(data,model,opt,probe,weight,cfg,fold,epoch,max(counts))
        if epoch+1 in counts:
            pred=t.predict(data,model,boundary,hi,cfg)
            score=t.direction_loss(data,pred,boundary,hi)
            trials.append(dict(generation=fold,epoch=epoch+1,inner_score=score,inner_train_rows=len(probe),
                               inner_first_validation_ns=int(data.meta.signal_ns.iat[boundary]),
                               inner_last_train_ns=int(data.meta.signal_ns.iloc[probe].max()),inner_direction_n=n))
    restore(model,opt,saved)
    best=min(trials,key=lambda r:(r["inner_score"],r["epoch"]))
    return best["epoch"],trials


def run():
    torch.set_num_threads(2)
    cfg=replace(t.base,name="nested_epochs")
    root=t.HERE/"runs"/cfg.name
    root.mkdir(parents=True,exist_ok=True)
    data=t.Archive()
    model,opt=t.initialized(data,cfg)
    last=0
    weekly=[];all_trials=[];steps=[]
    for num,fold in enumerate(data.folds):
        stop=fold["train_stop"]
        chosen,trials=select(data,model,opt,last,stop,cfg,num)
        all_trials.extend(trials)
        sample=t.weekly_sample(last,stop,cfg,num)
        w=t.weekly_weights(data,sample,last,cfg)
        for e in range(chosen):
            stat=t.train_epoch(data,model,opt,sample,w,cfg,num,e,chosen)
            steps.append(dict(**stat,generation=num,epoch=e+1,selected=chosen,test_start=fold["test_start"]))
        pred=t.predict(data,model,fold["test_start_idx"],fold["test_stop"],cfg)
        pred["fold"]=fold["test_start"];pred["fold_id"]=fold["fold_id"];pred["variant"]="mamba_nested_epochs"
        weekly.append(pred)
        torch.save(model.state_dict(),root/f"gen_{num:02d}.pt")
        last=stop
        if num%8==0: print(num,chosen,flush=True)
    pd.DataFrame(steps).to_csv(root/"generations.csv",index=False)
    pd.DataFrame(all_trials).to_csv(root/"inner_by_week.csv",index=False)
    pd.DataFrame(all_trials).query("generation==0").rename(columns={"inner_score":"inner_dir_ll"}).to_csv(
        root/"inner_october.csv",index=False)
    (root/"config.json").write_text(json.dumps(asdict(cfg),indent=2),encoding="utf-8")
    pd.concat(weekly,ignore_index=True).to_parquet(root/"predictions.parquet",index=False)
    t.merge()


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--lane",choices=["primary","secondary"],default="primary")
    args=ap.parse_args()
    dst=t.HERE/"runs/nested_epochs"
    dst.mkdir(exist_ok=True,parents=True)
    name="device_lock" if args.lane=="primary" else "secondary_device_lock"
    with (t.HERE/name).open("a+b") as lock:
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:time.sleep(3)
        with (dst/"writer_lock").open("a+b") as writer:
            if not writer.tell():writer.write(b"0");writer.flush()
            writer.seek(0)
            while True:
                try:
                    msvcrt.locking(writer.fileno(),msvcrt.LK_NBLCK,1)
                    break
                except OSError:time.sleep(2)
            if not (dst/"predictions.parquet").is_file():run()
