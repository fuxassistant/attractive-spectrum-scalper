"""Prior four-week cash rank per mechanic and session with an October held-out warmup."""
import json
import argparse
from pathlib import Path
import msvcrt
import time
import numpy as np
import pandas as pd
import torch
import train as t


def run(data,name):
    cfg=t.CONFIGS[name]
    model,opt=t.initialized(data,cfg)
    ids=np.arange(data.inner_stop)
    w=data.weights(ids)
    for epoch in range(8):
        t.train_epoch(data,model,opt,ids,w,cfg,0,epoch,8)
    october=t.predict(data,model,data.inner_stop,data.folds[0]["train_stop"],cfg)
    frame=pd.read_parquet(t.HERE/"runs"/name/"predictions.parquet")
    full=pd.concat([october,frame],ignore_index=True).merge(
        data.meta[["origin_id","date","scale","family","session_bucket"]],on="origin_id",validate="one_to_one")
    full["date"]=pd.to_datetime(full.date)
    quality=np.maximum(full.ev_follow,full.ev_invert).to_numpy()
    all_thresholds=[]
    action=np.zeros(len(full),int)
    for fold in data.folds:
        start=pd.Timestamp(fold["test_start"])
        history=full.date.lt(start)&full.date.ge(start-pd.Timedelta(weeks=4))
        test=full.date.between(start,pd.Timestamp(fold["test_end"]))
        for (scale,family,session),current in full[test].groupby(["scale","family","session_bucket"]):
            same_mech=full.scale.eq(scale)&full.family.eq(family)
            group=history&same_mech&full.session_bucket.eq(session)
            source="mechanic_session"
            if group.sum()<25:group=history&same_mech;source="mechanic"
            if group.sum()<25:group=history;source="all"
            assert group.sum()>=25 and full.loc[group,"date"].max()<start
            threshold=float(np.median(quality[group]))
            idx=current.index.to_numpy()
            side=np.where(current.ev_follow>=current.ev_invert,1,-1)
            action[idx]=np.where(quality[idx]>=threshold,side,0)
            all_thresholds.append(dict(variant="mamba_"+name,week=str(start.date()),scale=scale,family=family,
                session=session,source=source,prior=len(full[group]),test=len(current),threshold=threshold,
                prior_last=str(full.loc[group,"date"].max().date()),taken=int(np.count_nonzero(action[idx]))))
    full["action_rank50"]=action
    scores=frame.drop(columns=["action_rank50"],errors="ignore").merge(full[["origin_id","action_rank50"]],
        on="origin_id",validate="one_to_one")
    folder=t.HERE/"runs"/name
    dest=folder/"rank.tmp.parquet"
    scores.to_parquet(dest,index=False)
    dest.replace(folder/"predictions.parquet")
    pd.DataFrame(all_thresholds).to_csv(folder/"rank_thresholds.csv",index=False)
    october.to_parquet(folder/"rank_startup.parquet",index=False)
    print(name,len(scores),scores.action_rank50.value_counts().to_dict())


if __name__=="__main__":
    torch.set_num_threads(2)
    ap=argparse.ArgumentParser()
    ap.add_argument("--lane",choices=["primary","secondary"],default="primary")
    args=ap.parse_args()
    name="device_lock" if args.lane=="primary" else "secondary_device_lock"
    with (t.HERE/name).open("a+b") as lock:
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:time.sleep(2)
        d=t.Archive()
        for n in ["core","no_break"]:
            if not (t.HERE/"runs"/n/"rank_thresholds.csv").is_file():run(d,n)
        t.merge()
