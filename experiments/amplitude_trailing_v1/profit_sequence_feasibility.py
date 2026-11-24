"""Exact sufficient exclusion of mechanically unreachable trailing amendments at a live gate.

An amendment must improve the incumbent and sit one tick behind the executable quote.
The original target preempts an amendment at the same timestamp. Test those constraints
at the most favorable quote still strictly short of target, then test earliest venue arrival.
Passing this upper-bound test means possible under the contract, not probable on a market path.
"""
import argparse
import json
from pathlib import Path

from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,NS,save_json
from experiments.amplitude_oracle_v1.run import sha256
import numpy as np
import pandas as pd


FIELDS=KEY+["gate_ns","fill_offset","entry_price","target_px","stop_px","risk"]


def inputs(meta,source=SOURCE):
    pieces=[]
    for date,q in meta.groupby("date",sort=False):
        k=pd.read_parquet(source/"days"/(date+".parquet"),columns=FIELDS)
        g=q[KEY+["gate_ns"]].merge(k,on=KEY+["gate_ns"],how="left",validate="one_to_one")
        g.index=q.index
        pieces.append(g)
    out=pd.concat(pieces).sort_index()
    if out[FIELDS].isna().any().any() or not out[KEY+["gate_ns"]].equals(meta[KEY+["gate_ns"]]):
        raise ValueError("Causal gate geometry not aligned")
    return out


def masks(g,config=None):
    if config is None:
        config=json.loads((SOURCE/"protocol.json").read_text())["config"]
    n=len(g)
    tick=float(config["tick"])
    fee=float(config["fee"])
    lat=round(config["latency_ms"]*1e6)
    side=g.side.to_numpy()
    entry=side*g.entry_price.to_numpy()
    target=side*g.target_px.to_numpy()
    incumbent=side*g.stop_px.to_numpy()
    risk=g.risk.to_numpy()
    fill=g.origin_ns.to_numpy(dtype="int64")+g.fill_offset.to_numpy(dtype="int64")
    gate=g.gate_ns.to_numpy(dtype="int64")
    if np.max(np.abs(target-np.rint(target/tick)*tick),initial=0)>1e-7:
        raise ValueError("Target not on tick grid")
    max_mark=(np.rint(target/tick)-1)*tick
    cap=np.floor((max_mark-tick)/tick+1e-8)
    mat=np.ones((n,len(ORDERS)),bool)
    cause=np.full((n,len(ORDERS)),"possible",dtype=object)
    for arm,(name,activation,width,floor,min_age) in enumerate(config["treatments"]):
        if name!=ORDERS[arm]:
            raise ValueError("Different policy ordering")
        if activation<0:
            cause[:,arm]="hard"
            continue
        threshold=max_mark-entry-fee+1e-9>=activation*risk
        proposed=np.ceil((max_mark-width*risk)/tick-1e-8)
        floor_ok=np.ones(n,bool)
        if floor is not None:
            level=np.ceil((entry+fee+floor*risk)/tick-1e-8)
            floor_ok=level<=cap
            proposed=np.maximum(proposed,level)
        improved=np.minimum(proposed,cap)*tick>incumbent+1e-9
        clock_ok=np.maximum(gate,fill+round(min_age*NS))+lat<fill+round(config["horizon_s"]*NS)
        mat[:,arm]=threshold&floor_ok&improved&clock_ok
        cause[:,arm]=np.select([~threshold,~floor_ok,~improved,~clock_ok],
            ["threshold_beyond_target","floor_cannot_fit","no_better_tick","arrival_after_timeout"],"possible")
    return mat,cause


def choose(pred,risk,rule,feasible):
    from . import profit_sequence_model as M
    if pred.shape[:2]!=feasible.shape or not feasible[:,0].all():
        raise ValueError("Unaligned feasibility or missing hard fallback")
    p=pred.copy()
    p[:,:,0]=np.where(feasible,p[:,:,0],-1e9)
    return M.pick(p,risk,rule)


def audit(root):
    from . import profit_sequence_model as M
    days=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    meta=pd.concat([pd.read_parquet(root/"tapes"/d/"meta.parquet",columns=KEY+["gate_ns"]) for d in days],ignore_index=True)
    g=inputs(meta)
    mask,cause=masks(g)
    raw=M.read_raw(meta)
    out=root/"development_feasibility"
    out.mkdir(exist_ok=True)
    counts=[]
    q=g[KEY+["gate_ns"]].copy()
    for j,arm in enumerate(ORDERS):
        excluded=~mask[:,j]
        both=np.isfinite(raw[:,0]).all(1)&np.isfinite(raw[:,j]).all(1)
        equal=np.isclose(raw[:,0],raw[:,j],rtol=0,atol=2e-6,equal_nan=True).all(1)
        inconsistent=excluded&~equal
        if inconsistent.any():
            raise ValueError(f"Impossible arm had different path on {g.loc[inconsistent,KEY].head(1).to_dict('records')}")
        q["can_"+arm]=mask[:,j]
        for reason in np.unique(cause[:,j]):
            val=cause[:,j]==reason
            counts.append(dict(arm=arm,reason=reason,gate_rows=int(val.sum()),known_pairs=int((val&both).sum()),
                sessions=g.loc[val,"date"].nunique(),changed_money=int((val&both&(np.abs(raw[:,j,0]-raw[:,0,0])>1e-6)).sum())))
    q.to_parquet(out/"feasible_gates.parquet",index=False)
    pd.DataFrame(counts).to_csv(out/"mechanical_exclusions.csv",index=False)
    save_json(out/"receipt.json",dict(status="PASS",dates=days,gates=len(g),
        impossible_plan_rows=int((~mask).sum()),rows_with_any_impossible=int((~mask).any(1).sum()),outcome_path_disagreements=0,
        code_sha=sha256(Path(__file__)),tick=.10,fee=.30,latency_ms=100,
        note="For each excluded plan, hard and proposed plan had matching complete or censored net, MAE, giveback and holding. Positive eligibility is structural possibility only."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    audit(p.parse_args().root)
