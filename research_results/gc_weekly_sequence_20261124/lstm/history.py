"""Compare actual past-minute lengths with the same GPU model, data and earned epoch."""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from dataclasses import replace
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from execution_cohort import summarize
from network import BASE,MarketLSTM
from train import DATA,EPOCHS,HERE,SEED,Data,cut,fit_one,predict


def scalar(row,minute):
    dx=minute.c-minute.o
    width=minute.h-minute.l
    qty=minute.qty
    return [row.side*dx/row.scale,width/row.scale,row.side*(2*(minute.c-minute.l)/width-1) if width>0 else 0.,
            np.log1p(qty),np.log1p(qty/abs(dx)) if dx else np.nan,
            row.side*minute.imb/qty if qty else np.nan,row.side*(minute.c-minute.turnover/qty)/row.scale if qty else np.nan,
            np.log1p(qty/width) if width>0 else np.nan,1.]


def build():
    spec=importlib.util.spec_from_file_location("native_minute_builder",DATA/"build.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.STEPS=120
    meta=pd.read_parquet(DATA/"meta.parquet")
    filename=mod.OLD/"features"/"minutes.parquet"
    minute=pd.read_parquet(filename)
    x,qa=mod.sequences(meta,minute)
    with np.load(DATA/"arrays.npz") as raw:
        old=raw["seq"]
        for i in range(0,len(x),2000):
            np.testing.assert_array_equal(x[i:i+2000,-60:],old[i:i+2000])
    np.testing.assert_array_equal(meta.last_minute_available_ns,qa.last_minute_available_ns)
    rng=np.random.default_rng(379)
    sampled=np.r_[rng.choice(len(x),26,replace=False),np.flatnonzero((qa.available_history_minutes>60)&(qa.available_history_minutes<120))[:12]]
    verified=0
    cols=minute.columns
    ns=60_000_000_000
    for i in np.unique(sampled):
        r=meta.iloc[i]
        frame=minute[(minute.utc_date==r.utc_date)&(minute.symbol==r.symbol)&(minute.available_ns<=r.signal_ns)].sort_values("t_ns")
        expected=np.full((120,9),np.nan,np.float32);expected[:,-1]=0
        if len(frame):
            by_time=frame.set_index("t_ns")
            anchor=int(frame.t_ns.iloc[-1])
            if r.signal_ns-anchor<=75_000_000_000 and r.signal_ns>=frame.selector_ns.iloc[0]:
                for j in range(119,-1,-1):
                    t=anchor-(119-j)*ns
                    if t not in by_time.index or t-ns<r.segment_start:break
                    m=by_time.loc[t]
                    if not m.valid or m.epoch!=r.epoch:break
                    expected[j]=scalar(r,m);verified+=1
        np.testing.assert_allclose(x[i],expected,rtol=2e-6,atol=2e-6,equal_nan=True)
    np.save(HERE/"history120.npy",x)
    m=x[:,:,-1].sum(axis=1)
    check=dict(rows=len(x),shape=list(x.shape),fully_120=int((m==120).sum()),more_than_60=int((m>60).sum()),
          no_complete_minute=int((m==0).sum()),exact_last_60_rows=len(x),scalar_origins=len(np.unique(sampled)),
          verified_scalar_minutes=verified,max_publication_after_decision=int((qa.last_minute_available_ns-meta.signal_ns).max()),
          minutes_sha256=mod.sha(filename))
    (HERE/"history120_verification.json").write_text(json.dumps(check,indent=2))
    print(check,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--build",action="store_true")
    ap.add_argument("--minutes",nargs="+",type=int,default=[5,15])
    ap.add_argument("--completed-only",action="store_true")
    args=ap.parse_args()
    if args.build:return build()
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    data=Data()
    full=data.seq
    long=np.load(HERE/"history120.npy",mmap_mode="r") if 120 in args.minutes else None
    base=pd.read_parquet(HERE/"execution_cohort.parquet")
    base=base[base.model.eq("physical_balanced")].copy()
    assert base.fold.nunique()==44
    previous_base=None;prev_fold=None;previous_raw={}
    records=[];complete=[];qa=[]
    for fold in [data.inner,*data.folds]:
        root=HERE/"runs"/"cohort_cuda_physical_balanced"/fold["tag"]
        base_info=json.loads((root/"receipt.json").read_text())
        idx=EPOCHS.index(base_info["epoch"])
        stage=[];recent={}
        for h in args.minutes:
            name=f"history_cuda_{h:03d}"
            if args.completed_only and not (HERE/"runs"/name/fold["tag"]/"receipt.json").exists():break
            if not args.completed_only and time.time()>datetime(2026,11,24,8,35,tzinfo=timezone.utc).timestamp():break
            data.seq=long if h==120 else full
            recipe=replace(BASE,name=name,history_minutes=h)
            rec=fit_one(data,recipe,fold,previous_base,SEED,"cuda")
            assert rec["epoch"]==base_info["epoch"]
            with np.load(HERE/"runs"/name/fold["tag"]/"outputs.npz") as block:
                raw=block["probs"].copy()
            recent[h]=raw
            if previous_base is None:continue
            p=raw[idx]
            if fold["fold_id"] in [0,14,29,43]:
                ck=torch.load(HERE/"runs"/name/fold["tag"]/"weights.pt",map_location="cuda",weights_only=True)
                net=MarketLSTM(ck["seq_size"],ck["static_size"],recipe).cuda();net.load_state_dict(ck["state"])
                lo,hi=fold["test_start_idx"],fold["test_stop"]
                ss,xx=data.normalized(fold,start=lo,end=hi)
                replay=predict(net,ss[:,-h:].cuda(),xx.cuda(),data.p[lo:hi].cuda(),0,hi-lo,data.scale[lo:hi])
                np.testing.assert_allclose(p,replay,rtol=2e-5,atol=1e-5)
                qa.append(dict(fold=fold["tag"],minutes=h,rows=hi-lo,max_delta=float(abs(p-replay).max())))
            cal=previous_raw[h][idx].copy();cal[:,5]=.5+cal[:,2]*(cal[:,5]-.5)
            gap=cut(cal,data.exp_labels[prev_fold["test_start_idx"]:prev_fold["test_stop"]])
            score=.5+p[:,2]*(p[:,5]-.5)
            z=base[base.fold.eq(fold["tag"])].copy()
            assert np.array_equal(z.origin_id.to_numpy(),data.ids[fold["test_start_idx"]:fold["test_stop"]])
            z["model"]=f"{h}min";z["threshold"]=gap;z["action"]=np.where(abs(score-.5)>=gap,np.where(score>=.5,1,-1),0)
            z["p_break"]=p[:,0];z["p_reach"]=p[:,2];z["p_follow"]=p[:,5];z["ev_follow"]=p[:,-2];z["ev_invert"]=p[:,-1]
            stage.append(z)
        if len(recent)<len(args.minutes):break
        if stage:
            records.extend(stage);complete.append(fold["tag"])
        previous_base=base_info;previous_raw=recent;prev_fold=fold
        if fold["fold_id"] in [0,14,29,43] and records:
            save(records,base,complete,args.minutes)
    if records:save(records,base,complete,args.minutes)
    tag="history_"+"_".join(map(str,args.minutes))
    (HERE/(tag+"_verification.json")).write_text(json.dumps(dict(weeks=len(complete),replayed=qa),indent=2))


def save(rows,base,complete,minutes):
    baseline=base[base.fold.isin(complete)].assign(model="60min")
    result=pd.concat([baseline,*rows],ignore_index=True)
    tag="history_"+"_".join(map(str,minutes))
    result.to_parquet(HERE/(tag+".parquet"),index=False)
    summarize(result,tag,"60min",[f"{h}min" for h in minutes])


if __name__=="__main__":main()
