"""Economic effect of feature, temporal and training-population ablations on identical outer dates/gates."""
import argparse
import json
from pathlib import Path

from . import profit_sequence_model as M
from . import profit_sequence_controls as C
from . import profit_sequence_train as T
from . import profit_sequence_transfer as U
from .profit_sequence_data import DEST,SOURCE,KEY,save_json
import numpy as np
import pandas as pd


def keys(kind,cfg):
    return (kind,cfg["arch"],cfg["seed"],cfg.get("mode"),cfg.get("seconds"),cfg.get("clock"),cfg.get("shared"),
        cfg.get("substitute"),cfg.get("population"),cfg.get("native_sampling"),cfg.get("shuffle_order",False),
        cfg.get("shuffle_labels",False),cfg.get("criterion","direct"),cfg.get("subset",1))


def contrast(kind,cfg):
    if kind in ["direct","binary"]:
        base=dict(cfg,mode="joint",seconds=60,shuffle_order=False,shuffle_labels=False,criterion="direct",subset=1)
        base.pop("substitute",None)
        label=(cfg.get("substitute") or ("shuffle_order" if cfg["shuffle_order"] else None) or
               ("shuffle_labels" if cfg["shuffle_labels"] else None) or (cfg["mode"] if cfg["mode"]!="joint" else None) or
               ("seconds_"+str(cfg["seconds"]) if cfg["seconds"]!=60 else None) or
               ("one_of_"+str(cfg["subset"])+"_sessions" if cfg["subset"]>1 else None) or
               (cfg["criterion"] if cfg["criterion"]!="direct" else None))
        return kind,base,label
    if kind=="native":
        return kind,dict(cfg,native_sampling="seconds"),(cfg["native_sampling"] if cfg["native_sampling"]!="seconds" else None)
    if kind=="transfer":
        base=dict(cfg)
        del base["population"]
        return "binary",base,cfg["population"]
    if kind=="hurdle" and cfg["clock"]!="wall":
        return kind,dict(cfg,clock="wall",seconds=60),cfg["clock"]
    if kind=="hurdle" and cfg["shared"]:
        return kind,dict(cfg,shared=False),"shared_sign"
    if kind=="hurdle":
        base=dict(cfg)
        del base["shared"],base["clock"]
        return "direct",base,"independent_hurdle"
    raise ValueError(kind)


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    models={}
    folders=[("direct","cv"),("binary","binary_cv"),("hurdle","hurdle_cv"),("transfer","transfer_cv"),("native","native_clock_cv")]
    for kind,sub in folders:
        for f in sorted((root/sub).glob("*/*/scored.json")):
            rec=json.loads(f.read_text())
            cfg=rec["cfg"]
            if cfg["epochs"]<15:
                continue
            mk=keys(kind,cfg)
            if mk not in models:
                models[mk]=dict(cfg=cfg,kind=kind,folds={})
            models[mk]["folds"][rec["fold"]]=f.parent/"blocked_decisions.parquet"
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if "2025-12-01"<=d<"2026-03-01"]
    meta=pd.concat([pd.read_parquet(root/"tapes"/d/"meta.parquet",columns=KEY+["gate_ns","relative_position"]) for d in dates],ignore_index=True)
    raw=M.read_raw(meta)
    ok=np.isfinite(raw).all((1,2))
    primary=U.populations(meta)["executable_clock"]
    cache={}
    def load(mk):
        if mk in cache:return cache[mk]
        fs=models[mk]["folds"]
        if set(fs)!=set(T.FOLDS):return None
        z=pd.concat([pd.read_parquet(fs[f],columns=KEY+["arm_guard","arm_net"]) for f in T.FOLDS],ignore_index=True)
        if not meta[KEY].equals(z[KEY]):
            raise ValueError("Ablation gates mismatched")
        cache[mk]=z[["arm_net","arm_guard"]].to_numpy()
        return cache[mk]
    tr=[]
    ii=np.arange(len(meta))
    for mk,rec in models.items():
        cfg=rec["cfg"]
        kind=rec["kind"]
        base_kind,b_cfg,label=contrast(kind,cfg)
        bk=keys(base_kind,b_cfg)
        if label is None or bk not in models:continue
        left=load(bk)
        right=load(mk)
        if left is None or right is None:continue
        for j,mode in enumerate(["net","guard"]):
            a=left[:,j]
            b=right[:,j]
            delta=raw[ii,a,0]-raw[ii,b,0]
            for pop,mask in [("dense",np.ones(len(meta),bool)),("executable",primary)]:
                valid=ok&mask
                g=pd.DataFrame(dict(date=meta.date,net=np.where(valid,delta,0.),n=valid,active_base=valid&(a!=0),
                    active_alt=valid&(b!=0),different=valid&(a!=b))).groupby("date").sum().reindex(dates,fill_value=0)
                g["mean"]=g.net/np.maximum(1,g.n)
                g["kind"]=kind
                g["arch"]=cfg["arch"]
                g["seed"]=cfg["seed"]
                g["reference"]=base_kind
                g["contrast"]=label
                g["variant_family"]=M.signature({k:v for k,v in cfg.items() if k!="seed"})
                g["rule"]=mode
                g["population"]=pop
                tr.append(g.reset_index())
    panel=pd.concat(tr,ignore_index=True)
    panel.to_parquet(out/"paired_days.parquet",index=False)
    agg=["kind","arch","variant_family","reference","contrast","rule","population"]
    # Within date average the paired performance over matched training seeds; do not multiply the session count.
    daily=panel.groupby(agg+["date"],as_index=False).agg(gate_mean=("mean","mean"),day_net=("net","mean"),
        changes=("different","mean"),gates=("n","mean"),seeds=("seed","nunique"))
    rows=[]
    rng=np.random.default_rng(7651)
    def report(d,info):
        v=d.gate_mean.to_numpy()
        cash=d.day_net.to_numpy()
        draws=rng.integers(0,len(v),(2500,len(v)))
        block=C.moving_block_means(v,rng,draws=2500)
        rows.append(dict(**info,sessions=len(v),min_seeds=d.seeds.min(),n=d.gates.sum(),action_disagreement=d.changes.sum()/max(1,d.gates.sum()),
            ref_minus_alt_mean=v.mean(),ci025=np.quantile(v[draws].mean(1),.025),ci975=np.quantile(v[draws].mean(1),.975),
            five_session_ci025=np.quantile(block,.025),five_session_ci975=np.quantile(block,.975),
            ref_minus_alt_usd_per_day=cash.mean(),daily_ci025=np.quantile(cash[draws].mean(1),.025),daily_ci975=np.quantile(cash[draws].mean(1),.975)))
    for group,d in daily.groupby(agg):
        report(d,dict(zip(agg,group)))
    pd.DataFrame(rows).to_csv(out/"matched_comparisons.csv",index=False)
    rows.clear()
    groupcols=["kind","contrast","rule","population"]
    # The predeclared temporal-order claim concerns deep backbones. Average their paired difference by day.
    deep=daily[daily.arch.isin(["cnn","gru","transformer"])]
    pooled=deep.groupby(groupcols+["date"],as_index=False).agg(gate_mean=("gate_mean","mean"),day_net=("day_net","mean"),
        changes=("changes","mean"),gates=("gates","mean"),seeds=("seeds","min"),backbones=("arch","nunique"))
    for group,d in pooled.groupby(groupcols):
        report(d,dict(zip(groupcols,group))|{"backbones":int(d.backbones.min())})
    pd.DataFrame(rows).to_csv(out/"pooled_deep.csv",index=False)
    save_json(out/"receipt.json",dict(outer_dates=dates,candidate_models=len(models),complete_paired_model_specs=daily.variant_family.nunique(),
        sign="positive means the specified reference outperformed the variant, same all-arm-complete gates and same matching seed; intervals descriptive across prespecified contrasts"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    run(a.root,a.output or a.root/"development_ablation_pairs")
