"""Teacher-only physical exit equivalence, exact optimal sets and 0.10R near-optimal sets before March."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,save_json
from .profit_sequence_feasibility import masks,FIELDS


def bits(flags):
    return (flags.astype(np.int16)*(2**np.arange(flags.shape[1],dtype=np.int16))).sum(1).astype(np.int16)


def run(root):
    out=root/"development_teacher_targets"
    out.mkdir(exist_ok=True)
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    frames=[]
    for d in dates:
        cols=FIELDS+[key+"_"+arm for key in ["hold","net","mae","dd"] for arm in ORDERS]
        q=pd.read_parquet(SOURCE/"days"/(d+".parquet"),columns=cols)
        q=q[q.gate_ns.ge(0)].sort_values(KEY).reset_index(drop=True)
        can,_=masks(q)
        net=q[["net_"+k for k in ORDERS]].to_numpy()
        hold=q[["hold_"+k for k in ORDERS]].to_numpy()
        mae=q[["mae_"+k for k in ORDERS]].to_numpy()
        dd=q[["dd_"+k for k in ORDERS]].to_numpy()
        complete=np.isfinite(net).all(1)&np.isfinite(hold).all(1)&np.isfinite(mae).all(1)&np.isfinite(dd).all(1)
        keep=q[KEY+["gate_ns","risk"]].copy()
        keep["teacher_all_known"]=complete
        keep["structurally_possible_mask"]=bits(can)
        keep["possible_choices"]=can.sum(1)
        ns=np.rint(np.where(np.isfinite(hold),hold,-1)*1e9).astype("int64")
        same=ns[:,:,None]==ns[:,None,:]
        # Every arm with identical exit nanosecond, entry and native tape must have identical cash and excursions.
        for values in [net,mae,dd]:
            diff=np.abs(values[:,:,None]-values[:,None,:])
            if np.any((diff>1e-7)&same&complete[:,None,None]):
                raise AssertionError("Same physical exit produced different terminal path")
        class_ids=same.argmax(2)
        class_ids[~complete]=-1
        for j,arm in enumerate(ORDERS):
            keep["teacher_exit_class_"+arm]=class_ids[:,j]
        count=(class_ids==np.arange(len(ORDERS))[None,:]).sum(1)
        best=np.where(complete,np.max(net,axis=1),np.nan)
        exact=complete[:,None]&(np.abs(net-best[:,None])<1e-7)
        near=complete[:,None]&(net>=best[:,None]-.10*q.risk.to_numpy()[:,None]-1e-7)
        # Feasibility affects action aliases, never the pointwise optimum.
        if np.any(np.abs(np.nan_to_num(best)-np.nan_to_num(np.where(complete,np.max(np.where(can,net,-np.inf),axis=1),np.nan)))>1e-7):
            raise AssertionError("Mechanical exclusion removed the hindsight maximum")
        keep["teacher_distinct_exits"]=np.where(complete,count,-1)
        keep["teacher_best_delta_usd"]=best-net[:,0]
        keep["teacher_best_mask"]=bits(exact)
        keep["teacher_best_feasible_mask"]=bits(exact&can)
        keep["teacher_near_010r_feasible_mask"]=bits(near&can)
        keep["teacher_best_count"]=np.where(complete,exact.sum(1),-1)
        keep["teacher_best_feasible_count"]=np.where(complete,(exact&can).sum(1),-1)
        keep["teacher_near_feasible_count"]=np.where(complete,(near&can).sum(1),-1)
        frames.append(keep)
    g=pd.concat(frames,ignore_index=True)
    g.to_parquet(out/"teacher_only.parquet",index=False)
    v=g[g.teacher_all_known].copy()
    v["month"]=v.date.str[:7]
    v["oracle_improves"]=v.teacher_best_delta_usd>1e-7
    v["false_optimal_aliases"]=v.teacher_best_count-v.teacher_best_feasible_count
    v["exact_multiple"]=v.teacher_best_count>1
    v["after_multiple"]=v.teacher_best_feasible_count>1
    v["hard_within_010r"]=(v.teacher_near_010r_feasible_mask&1)!=0
    def summarize(z):
        return dict(gate_n=len(z),sessions=z.date.nunique(),mean_distinct_exits=z.teacher_distinct_exits.mean(),
            all_seven_same=(z.teacher_distinct_exits==1).mean(),mean_best_action_count=z.teacher_best_count.mean(),
            mean_best_feasible_count=z.teacher_best_feasible_count.mean(),mean_near_feasible_count=z.teacher_near_feasible_count.mean(),
            exact_tie_fraction=z.exact_multiple.mean(),feasible_tie_fraction=z.after_multiple.mean(),
            unreachable_optimal_aliases=int(z.false_optimal_aliases.sum()),hard_within_010r=z.hard_within_010r.mean(),
            mean_oracle_gain=z.teacher_best_delta_usd.mean())
    rows=[{"period":"all","oracle_group":"all",**summarize(v)}]
    for val,q in v.groupby("oracle_improves"):
        rows.append(dict(period="all",oracle_group="improves" if val else "hard_optimal",**summarize(q)))
    for val,q in v.groupby("month"):
        rows.append(dict(period=val,oracle_group="all",**summarize(q)))
    pd.DataFrame(rows).to_csv(out/"teacher_ambiguity.csv",index=False)
    v.groupby("teacher_distinct_exits").size().rename("gate_rows").to_csv(out/"effective_menu.csv")
    save_json(out/"receipt.json",dict(status="COMPLETE",gates=len(g),complete=len(v),unknown=int((~g.teacher_all_known).sum()),last_date=max(dates),
        order=ORDERS,bit_encoding="bit j denotes policy j in the saved order",unknown_sets="bitfield 0 and counts -1 when any arm is censored",
        permissions="Columns beginning teacher_ are post-outcome labels. They are excluded from the causal controller and all forecast datasets.",
        near_optimum_definition="0.10R below exact best feasible cash outcome, an optional imitation tolerance; distinct from the strict/favorable trade-quality grades."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    run(p.parse_args().root)
