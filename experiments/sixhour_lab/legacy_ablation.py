"""Replay the saved weekly action model with controlled interventions on its inputs."""
import argparse
from datetime import datetime,timezone
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from .legacy import REPO,RESULT,SCRATCH


class Changed:
    def __init__(self,data,label):
        self.data=data;self.label=label
        m=data.manifest
        self.poi=np.arange(*m["groups"]["poi"]);self.external=np.arange(*m["groups"]["external"])
        names=m["feature_names"]
        self.tokens=[[[names.index(n) for n in token] for token in pair] for pair in m["ordered_visit_features"].values()]
        self.touched=0
    def __getitem__(self,ids):
        raw=np.array(self.data.X[ids],copy=True)
        label=self.label
        if label=="original":return raw
        if label=="swap_complete_visits":
            changed=np.zeros(len(ids),bool)
            for left,right in self.tokens:
                full=np.isfinite(raw[:,left+right]).all(axis=1)
                rows=np.flatnonzero(full)
                if not len(rows):continue
                a=np.ix_(rows,left);b=np.ix_(rows,right)
                raw[a],raw[b]=raw[b].copy(),raw[a].copy()
                changed|=full
            self.touched+=changed.sum()
        elif label.startswith("lag"):
            stamp=self.data.time[ids]-7*86_400_000
            previous=self.data.time.searchsorted(stamp,"right")-1
            valid=(previous>=0)&((stamp-self.data.time[np.maximum(0,previous)])<=180_000)
            valid&=self.data.phase[np.maximum(0,previous)]==self.data.phase[ids]
            cols=self.external if label=="lag_external" else self.poi
            rows=np.flatnonzero(valid)
            if len(rows):
                assert (self.data.time[previous[rows]]<self.data.time[ids[rows]]).all()
                raw[np.ix_(rows,cols)]=self.data.X[np.ix_(previous[rows],cols)]
            self.touched+=len(rows)
        else:
            cols=self.external if label=="mask_external" else self.poi
            raw[:,cols]=np.nan
            self.touched+=len(ids)
        return raw


def run(seed,cost,until):
    name=f"seed{seed}_oneway{cost:g}"
    src=SCRATCH/name;save=RESULT/name
    if (save/"ablation_scores.csv").exists():return
    while not (save/"metrics.csv").exists():
        if datetime.now(timezone.utc)>=until:return
        time.sleep(25)
    os.environ["NUMBA_CACHE_DIR"]=str(SCRATCH/"numba_cache")
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(REPO/"src"))
    import torch
    from poi_strategy.config import Config
    from poi_strategy.cache import Dataset
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    from poi_strategy.replay import run_replay,summarize
    cfg=Config(**json.loads((src/"run_contract.json").read_text())["config"])
    norm=json.loads((src/"normalizer.json").read_text())
    data=Dataset(SCRATCH/"shared/cache",cfg.closing_buffer_minutes)
    names=data.manifest["feature_names"]
    model=ActionValue(names,range(len(names)),data.manifest["ordered_visit_features"],
        np.asarray(norm["mean"],np.float32),np.asarray(norm["std"],np.float32))
    torch.set_float32_matmul_precision("high");torch.set_num_threads(2)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=model.to(device).eval()
    official=pd.read_csv(src/"weekly_results.csv")
    weeks=official[official.policy.eq("enriched_adaptive")].sort_values("start_ms")
    labels=("original","swap_complete_visits","lag_external","lag_poi","mask_external","mask_poi")
    accounts={p:(cfg.initial_equity,0) for p in labels}
    result=[]
    for w in weeks.itertuples():
        folder=src/"weeks"/w.week
        ref=pd.read_parquet(folder/"enriched_adaptive_decisions.parquet",columns=["available_ms","position","equity_after"])
        ids=data.time.searchsorted(ref.available_ms.to_numpy())
        assert (data.time[ids]==ref.available_ms).all()
        args=tuple(np.asarray(x[ids]) for x in (data.close,data.fill,data.next_close,data.fill_contiguous,
            data.eligible,data.phase,data.mechanical_side))
        model.load_state_dict(torch.load(folder/"adaptive.pt",weights_only=True,map_location=device))
        head=head_arrays(model)
        for label in labels:
            changed=Changed(data,label)
            enc=embeddings(model,SimpleNamespace(X=changed),ids)
            eq,pos=accounts[label]
            trace,eq1,pos1=run_replay(enc,*args,*head,eq,pos,cfg.initial_equity,
                cfg.quantity_oz,cost,cfg.max_leverage,cfg.minimum_equity,0)
            accounts[label]=(eq1,pos1)
            metrics=summarize(trace,eq)
            metrics.update(policy=label,week=w.week,full_week=w.full_calendar_week,
                altered=changed.touched,position_disagreements=int(np.sum(trace[:,1]!=ref.position.to_numpy())),
                largest_equity_difference=float(np.max(abs(trace[:,4]-ref.equity_after.to_numpy()))))
            result.append(metrics)
    f=pd.DataFrame(result)
    f.to_csv(save/"ablation_weekly.csv",index=False)
    full=f[f.full_week]
    stats=full.groupby("policy").net_pnl.agg(["size","sum","median","mean","min","max"])
    stats["all_pnl"]=f.groupby("policy").net_pnl.sum()
    stats["positive_weeks"]=full.groupby("policy").net_pnl.apply(lambda s:(s>0).sum())
    stats["action_disagreements"]=f.groupby("policy").position_disagreements.sum()
    stats["changed_input_rows"]=f.groupby("policy").altered.sum()
    stats["decisions"]=f.groupby("policy").decisions.sum()
    stats.to_csv(save/"ablation_scores.csv")
    print(name,stats.to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--costs",nargs="+",type=float,default=[.10,.225])
    a=p.parse_args()
    for cost in a.costs:run(a.seed,cost,datetime.fromisoformat(a.until))
