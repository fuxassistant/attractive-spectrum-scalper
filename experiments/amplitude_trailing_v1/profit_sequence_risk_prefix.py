"""At a management decision, already realized drawdown can make a full-trade quality grade unattainable."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from . import profit_sequence_model as M
from .profit_sequence_data import DEST,SOURCE,KEY,save_json
from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256


def extract(root,dates):
    """Project gate X and use only actual fill..gate book suffixes. No outcome target reader."""
    records=[]
    for date in dates:
        cols=KEY+["gate_ns","fill_offset","entry_price","risk","live_adverse_r","live_age"]
        g=pd.read_parquet(root/"tapes"/date/"meta.parquet",columns=cols)
        day=episodes.load_native(date)
        # Last book at each exact available_ns. Native path is sliced at the decision, including its current mark.
        last=np.r_[day.t_ns[1:]!=day.t_ns[:-1],True]
        times=day.t_ns[last]
        bid=day.bid[last]
        ask=day.ask[last]
        seg=day.segment[last]
        rows=[]
        for r in g.itertuples(index=False):
            fill=int(r.origin_ns)+int(r.fill_offset)
            lo=times.searchsorted(fill,"right")-1
            end=times.searchsorted(int(r.gate_ns),"right")
            if lo<0 or end<=lo or seg[lo]<0 or seg[end-1]!=seg[lo]:
                raise ValueError("Inconsistent prefix support")
            px=(bid if r.side==1 else ask)[lo:end]
            path=int(r.side)*(px-r.entry_price)
            mae=max(0.,-path.min())/r.risk
            peak=np.maximum.accumulate(np.maximum(path,0.))
            dd=np.max(peak-path)/r.risk
            if abs(mae-r.live_adverse_r)>1e-7:
                raise ValueError("Prior MAE disagrees with existing causal grade input")
            rows.append((mae,dd))
        val=np.asarray(rows,dtype=float).reshape(-1,2)
        g["prior_mae_r"]=val[:,0]
        g["prior_giveback_r"]=val[:,1]
        g["strict_still_possible"]=(g.prior_mae_r<=.75+1e-7)&(g.prior_giveback_r<=1.+1e-7)
        g["favorable_still_possible"]=(g.prior_mae_r<=1.5+1e-7)&(g.prior_giveback_r<=2.+1e-7)
        records.append(g)
    return pd.concat(records,ignore_index=True)


def build(root):
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    out=root/"development_risk_prefix"
    out.mkdir(exist_ok=True)
    meta=extract(root,dates)
    prefix=out/"causal_grade_support.parquet"
    meta.to_parquet(prefix,index=False)
    # Outcomes opened only after writing the prefix-derived constraints.
    raw=M.read_raw(meta)
    y,known=M.targets(raw,meta.risk.to_numpy())
    counts=[]
    for label,j in [("strict",4),("favorable",5)]:
        possible=meta[label+"_still_possible"].to_numpy()
        menu=y[:,:,j].astype(bool)
        by_arm=np.isfinite(raw).all(2)
        invalid=menu&by_arm&~possible[:,None]
        if invalid.any():
            raise AssertionError("A complete exit passed a grade already violated before the decision")
        for split,mask in [("all",np.ones(len(meta),bool)),("training",meta.date.lt("2025-12-01").to_numpy()),
                           ("outer",meta.date.ge("2025-12-01").to_numpy())]:
            full=mask&known
            viable=full&possible
            some=menu.any(1)
            varies=some&~menu.all(1)
            counts.append(dict(grade=label,period=split,gate_rows=int(mask.sum()),data_complete=int(full.sum()),
                predecision_impossible=int((mask&~possible).sum()),predecision_impossible_complete=int((full&~possible).sum()),
                max_observed_success=int((full&some).sum()),hard_success=int((full&menu[:,0]).sum()),
                choice_can_change_grade=int((full&varies).sum()),still_possible=int(viable.sum()),
                success_fraction_all=float(some[full].mean()),success_fraction_still_possible=float(some[viable].mean()),
                changeable_fraction_all=float(varies[full].mean()),changeable_fraction_possible=float(varies[viable].mean())))
    pd.DataFrame(counts).to_csv(out/"risk_denominators.csv",index=False)
    classes=np.select([~meta.favorable_still_possible,~meta.strict_still_possible],["neither_risk_budget_left","only_favorable_budget_left"],"both_budgets_left")
    data=meta[["date","side","target_frac","live_age"]].copy()
    data["risk_budget_at_gate"]=classes
    data["all_known"]=known
    data["any_strict"]=np.where(known,y[:,:,4].any(1),np.nan)
    data["any_favorable"]=np.where(known,y[:,:,5].any(1),np.nan)
    data.groupby("risk_budget_at_gate").agg(gates=("date","size"),sessions=("date","nunique"),complete=("all_known","sum"),
        mean_gate_age=("live_age","mean"),any_strict=("any_strict","mean"),any_favorable=("any_favorable","mean")).to_csv(out/"budgets.csv")
    save_json(out/"receipt.json",dict(status="PASS",dates=dates,gates=len(meta),complete=int(known.sum()),
        snapshot_sha=sha256(prefix),code_sha=sha256(Path(__file__)),violations=0,
        semantics="The running gross MAE and peak-to-subsequent-trough drawdown are computed only from native executable quotes between actual fill and gate, before the paired outcomes are read. Passing the prefix budget is necessary but insufficient for a terminal grade."))


def calibration(root,actions,outfile):
    q=pd.read_parquet(actions)
    prior=pd.read_parquet(root/"development_risk_prefix"/"causal_grade_support.parquet",columns=
        KEY+["gate_ns","strict_still_possible","favorable_still_possible","prior_mae_r"])
    joined=q.merge(prior,on=KEY+["gate_ns"],how="left",validate="one_to_one")
    if joined.prior_mae_r.isna().any():raise ValueError("Missing causal risk prefix")
    raw=M.read_raw(joined)
    y,_=M.targets(raw,joined.risk.to_numpy())
    records=[]
    for role in ["base","expert"]:
        arm=joined[role].to_numpy()
        ix=np.arange(len(arm))
        known=np.isfinite(raw[ix,arm]).all(1)
        for grade,j,cap in [("strict",4,.75),("favorable",5,1.5)]:
            possible=joined[grade+"_still_possible"].to_numpy()
            p=joined["p_"+role+"_"+grade].to_numpy()
            truth=y[ix,arm,j]
            for mode,pred in [("raw",p),("known_prior_mae",np.where(joined.prior_mae_r.to_numpy()<=cap+1e-7,p,0.)),
                              ("known_prior_mae_and_giveback",np.where(possible,p,0.))]:
                clipped=np.clip(pred[known],1e-7,1-1e-7)
                obs=truth[known]
                records.append(dict(role=role,grade=grade,mode=mode,known=int(known.sum()),sessions=joined.loc[known,"date"].nunique(),
                    prior_budget_exhausted=int((known&~possible).sum()),mean_predicted=float(pred[known].mean()),actual=float(obs.mean()),
                    brier=float(((pred[known]-obs)**2).mean()),logloss=float(-(obs*np.log(clipped)+(1-obs)*np.log(1-clipped)).mean())))
    pd.DataFrame(records).to_csv(outfile,index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--calibrate",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if a.calibrate:
        calibration(a.root,a.calibrate,a.output or a.root/"development_risk_prefix"/"grade_calibration.csv")
    else:
        build(a.root)
