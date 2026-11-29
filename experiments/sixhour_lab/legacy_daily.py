"""Daily refits of the historical action-value model under a bounded training budget."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time
from .legacy import SCRATCH,RESULT,REPO


def daily(cost,seed,mode,until,export=False):
    key=f"seed{seed}_oneway{cost:g}"
    initial=SCRATCH/key
    dest=RESULT/(key+"_daily_"+mode+("_export" if export else ""))
    dest.mkdir(parents=True,exist_ok=True)
    features_dir=SCRATCH/(key+"_daily_"+mode+"_export")
    if export:features_dir.mkdir(parents=True,exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"]=str(SCRATCH/"numba_cache")
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(REPO/"src"))
    import numpy as np
    import pandas as pd
    import torch
    from poi_strategy.config import Config
    from poi_strategy.cache import Dataset
    from poi_strategy.learner import ActionValue,fit,embeddings,head_arrays
    from poi_strategy.replay import run_replay,summarize
    while not (RESULT/key/"metrics.csv").is_file():
        if datetime.now(timezone.utc)>=until:return
        time.sleep(30)
    cfg=Config(**json.loads((initial/"run_contract.json").read_text())["config"])
    data=Dataset(SCRATCH/"shared/cache",cfg.closing_buffer_minutes)
    norm=json.loads((initial/"normalizer.json").read_text())
    names=data.manifest["feature_names"]
    model=ActionValue(names,range(len(names)),data.manifest["ordered_visit_features"],
        np.asarray(norm["mean"],np.float32),np.asarray(norm["std"],np.float32))
    model.load_state_dict(torch.load(initial/"initial_enriched.pt",weights_only=True,map_location="cpu"))
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    model=model.to(device).eval()
    day_ms=86_400_000
    valid=np.flatnonzero(data.valid&data.train_candidate)
    first=pd.Timestamp(cfg.train_end).value//1_000_000
    starts=np.unique(np.asarray(data.time[valid])[data.time[valid]>=first]//day_ms)*day_ms
    equity=cfg.initial_equity;position=0
    checkpoint=dest/"resume.pt"
    records=[];offset=0
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        model.load_state_dict(saved["model"]);records=saved["records"]
        offset=len(records);equity=saved["equity"];position=saved["position"]
    for i in range(offset,len(starts)):
        if datetime.now(timezone.utc)>=until:break
        start=int(starts[i]);date=str(pd.Timestamp(start,unit="ms").date())
        ids=valid[np.searchsorted(data.time[valid],[start,start+day_ms])[0]:
            np.searchsorted(data.time[valid],start+day_ms)]
        if len(ids)==0:raise ValueError(date)
        rows=last=0
        if i>0:
            hist=data.train_indices(start)
            recent=hist[data.time[hist]>=start-cfg.replay_history_weeks*7*day_ms]
            older=hist[data.time[hist]<start-cfg.replay_history_weeks*7*day_ms]
            rng=np.random.default_rng(seed+start//day_ms)
            sample=np.r_[recent,rng.choice(older,min(len(older),cfg.rehearsal_rows),replace=False)]
            fraction=.4 if mode=="matched" else 1.
            update=np.sort(rng.choice(sample,max(1,int(len(sample)*fraction)),replace=False))
            fit(model,data,update,cfg,1,start,lambda *args,**kwargs:None,date)
            rows=len(update);last=int(data.label_known[update].max())
            assert last<start
        e=embeddings(model,data,ids)
        if export:
            arrays=head_arrays(model)
            np.savez_compressed(features_dir/(date+".npz"),time=data.time[ids],emb=e,
                w1=arrays[0],b1=arrays[1],w2=arrays[2],b2=arrays[3],cutoff=start,
                latest=last,anchor=equity,previous_position=position,eligible=data.eligible[ids],phase=data.phase[ids])
        args=tuple(np.asarray(x[ids]) for x in (data.close,data.fill,data.next_close,data.fill_contiguous,
            data.eligible,data.phase,data.mechanical_side))
        trace,equity,position=run_replay(e,*args,*head_arrays(model),equity,position,cfg.initial_equity,
            cfg.quantity_oz,cost,cfg.max_leverage,cfg.minimum_equity,0)
        day=summarize(trace,trace[0,3])
        day.update(date=date,rows=rows,latest_label=last,cutoff=start,end_position=int(position))
        records.append(day)
        if i%5==4 or i==len(starts)-1 or datetime.now(timezone.utc)>=until:
            pd.DataFrame(records).to_csv(dest/"daily.csv",index=False)
            temp=dest/"next.partial"
            torch.save(dict(model=model.state_dict(),records=records,equity=equity,position=position),temp)
            temp.replace(checkpoint)
            print(date,"days",len(records),"equity",equity,flush=True)
    (dest/"status.json").write_text(json.dumps(dict(done=len(records),total=len(starts),
        all_done=len(records)==len(starts),budget_fraction=.4 if mode=="matched" else 1.,
        scenario_cost_per_fill=cost,source=str(initial),model="enriched"),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--cost",type=float,default=.225)
    p.add_argument("--mode",choices=["matched","full"],default="matched")
    p.add_argument("--export",action="store_true")
    a=p.parse_args()
    daily(a.cost,a.seed,a.mode,datetime.fromisoformat(a.until),a.export)
