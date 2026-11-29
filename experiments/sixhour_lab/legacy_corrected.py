"""Refit the original GRU with the actual change since the first observed UTC minute close."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from .legacy import RESULT,SCRATCH
from .legacy_gc import upstream


def corrected_cache():
    source=SCRATCH/"shared/cache"
    dest=SCRATCH/"correctday/cache"
    dest.mkdir(parents=True,exist_ok=True)
    receipt=RESULT/"corrected_day_feature.json"
    if (dest/"manifest.json").is_file() and receipt.is_file():
        return dest
    meta=json.loads((source/"manifest.json").read_text())
    col=meta["feature_names"].index("day_prefix_change_atr")
    old=np.load(source/"X.npy",mmap_mode="r")
    row=np.load(source/"source_row.npy",mmap_mode="r")
    ref=np.load(source/"close.npy",mmap_mode="r")
    corrected=np.full(len(row),np.nan,np.float32)
    signature=np.full(len(row),np.nan,np.float32)
    off=0
    for p in sorted((SCRATCH/"market_repr_v1/lines").glob("*.parquet")):
        f=pd.read_parquet(p,columns=["timestamp_ms","close","atr_prior20"])
        t=f.timestamp_ms.to_numpy()
        close=f.close.to_numpy()
        day=t//86400000
        new=np.r_[True,np.diff(day)!=0]
        day_ref=close[np.maximum.accumulate(np.where(new,np.arange(len(t)),0))]
        start,end=row.searchsorted([off,off+len(f)])
        ix=row[start:end]-off
        atr=f.atr_prior20.to_numpy()[ix]
        assert np.array_equal(ref[start:end],close[ix])
        valid=(atr>0)&np.isfinite(atr)
        latest=day_ref[ix]
        signature[start:end]=np.divide(-latest,atr,out=np.full(len(ix),np.nan),where=valid)
        corrected[start:end]=np.divide(close[ix]-latest,atr,out=np.full(len(ix),np.nan),where=valid)
        off+=len(f)
    assert off==meta["source_rows"]
    assert np.allclose(old[:,col],signature,rtol=1e-6,atol=1e-5,equal_nan=True)
    tmp=dest/"X.partial"
    full=np.lib.format.open_memmap(tmp,"w+",dtype=np.float32,shape=old.shape)
    for i in range(0,len(old),32768):
        s=slice(i,i+32768)
        full[s]=old[s]
        full[s,col]=corrected[s]
    full.flush()
    del full
    tmp.replace(dest/"X.npy")
    for p in source.glob("*.npy"):
        if p.name!="X.npy" and not (dest/p.name).exists():
            os.link(p,dest/p.name)
    cut=pd.Timestamp(meta["train_end"]).value//1000000
    clock=np.load(source/"time.npy",mmap_mode="r")
    days={}
    for phase,mask in (("pre2025",clock<cut),("2025_onward",clock>=cut)):
        x=np.asarray(old[:,col])[mask]
        z=corrected[mask]
        valid=np.isfinite(x)&np.isfinite(z)
        days[phase]=dict(n=int(valid.sum()),original_q05_q50_q95=np.quantile(x[valid],[.05,.5,.95]).tolist(),
            corrected_q05_q50_q95=np.quantile(z[valid],[.05,.5,.95]).tolist(),
            corrected_positive=float((z[valid]>0).mean()),original_positive=float((x[valid]>0).mean()))
    record=dict(column=col,name=meta["feature_names"][col],rows=len(old),fully_checked_old_formula=True,
        source_minutes=off,original="-first observed UTC M1 close / atr_prior20",
        corrected="(current M1 close - first observed UTC M1 close) / atr_prior20",
        original_input_sha256=hashlib.sha256(np.ascontiguousarray(signature)).hexdigest(),
        corrected_input_sha256=hashlib.sha256(np.ascontiguousarray(corrected)).hexdigest(),periods=days)
    receipt.write_text(json.dumps(record,indent=2))
    meta["research_correction"]=record
    (dest/"manifest.json").write_text(json.dumps(meta,indent=2))
    return dest


def fit_one(cache,seed,fee,prefix="correctday"):
    from poi_strategy import pipeline
    from poi_strategy.config import Config
    name=f"{prefix}_seed{seed}_oneway{fee:g}"
    src=SCRATCH/name
    out=RESULT/name
    out.mkdir(exist_ok=True)
    src.mkdir(exist_ok=True)
    if (out/"metrics.csv").is_file():
        return
    original=SCRATCH/f"seed{seed}_oneway{fee:g}"
    # Core consumes precisely columns [0,88), all byte-identical; the affected
    # column belongs to the separate POI part of the enriched network.
    for name1 in ("initial_core.pt","initial_core_receipt.json"):
        if (original/name1).exists() and not (src/name1).exists():
            shutil.copy2(original/name1,src/name1)
    class Progress:
        def __init__(self,_):
            self.path=out/"progress.jsonl"
        def __call__(self,stage,**fields):
            with self.path.open("a",encoding="utf8") as file:
                file.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**fields),default=str)+"\n")
    pipeline.Progress=Progress
    cfg=Config(representation=str(SCRATCH/"market_repr_v1"),output=str(src),seed=seed,
        cost_per_fill_oz=fee,stress_cost_per_fill_oz=.25)
    pipeline.run(cfg,cache_root=cache)
    for filename in ("summary.csv","weekly_results.csv","run_contract.json","completion.json"):
        shutil.copy2(src/filename,out/filename)
    shutil.copy2(src/"report/report.json",out/"account_audit.json")
    shutil.copy2(RESULT/"corrected_day_feature.json",out/"input_change.json")
    if prefix!="correctday":
        shutil.copy2(RESULT/(prefix+"_manifest.json"),out/"extra_inputs.json")
    w=pd.read_csv(out/"weekly_results.csv")
    complete=w[w.full_calendar_week]
    stats=complete.groupby("policy").net_pnl.agg(["size","median","mean","sum","min","max"])
    stats["positive"]=complete.net_pnl.gt(0).groupby(complete.policy).sum()
    stats.to_csv(out/"metrics.csv")
    print(out.name, "complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    deadline=datetime.fromisoformat(p.parse_args().until)
    base=upstream()
    cache=corrected_cache()
    for seed,cost in ((31,.225),(31,.1),(73,.225)):
        if datetime.now(timezone.utc)<deadline:
            fit_one(cache,seed,cost)
