"""Frozen rule replay on reserved dates with matched costs, chronology and cash reference."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1.run import sha256
from . import dynamic_study as study
from . import dynamic_engine as engine
from .build import write_json


def check_baseline(paths, upstream, out):
    errors=[]
    count=0
    for date in sorted(json.loads((out/"development_complete.json").read_text())):
        src=pd.read_parquet(upstream/"days"/date/"outcomes.parquet",
                            columns=["entry_id","policy_id","status","net","mae","giveback","hold_s"])
        src=src[src.policy_id.eq(0)].set_index("entry_id")
        with np.load(out/(date+".npz")) as pack:
            result=pack["values"][:,0,0]
            ref=src.loc[pack["ids"]]
        if not np.array_equal(ref.status.eq(1),result[:,0].astype(bool)):
            errors.append((date,"censor"))
        for k,n in [(1,"net"),(2,"mae"),(3,"giveback"),(4,"hold_s")]:
            if not np.allclose(ref[n],result[:,k],atol=.0001,equal_nan=True):
                errors.append((date,n))
        count+=len(ref)
    write_json(out/"baseline_parity.json",{"count":count,"columns":["known","net","mae","giveback","hold_s"],"errors":errors})
    if errors:
        raise ValueError(str(errors[:10]))


def evaluate(paths, upstream, out):
    receipt=out/"evaluation_receipt.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    check_baseline(paths,upstream,out)
    cfg=json.loads((out/"frozen.json").read_text())["primary"]
    all_dates=sorted(json.loads((paths/"complete.json").read_text()))
    dates=[d for d in all_dates if d>=study.MARCH]
    menu=engine.rule_menu()
    ids=sorted({0,cfg["rule"],cfg["deploy_rule"]})
    fractions=sorted({.5,cfg["target"]})
    scenarios=[(100,.30),(250,.30),(500,.30),(250,.50),(500,.80)]
    spec={"freeze":sha256(out/"frozen.json"),"dates":dates,"rules":ids,"targets":fractions,
          "scenarios":scenarios,"mode":cfg["mode"],"source":sha256(Path(__file__)),
          "roles":{"candidate":[cfg["target"],cfg["rule"]],"primary":[cfg["target"],cfg["deploy_rule"]],
                   "matched_hard":[cfg["target"],0],"reference_hard":[.5,0]}}
    write_json(out/"evaluation_protocol.json",spec)
    all_rows=[]
    for d in dates:
        origins=pd.read_parquet(upstream/"days"/d/"origins.parquet",columns=["origin_id","eligible"])
        for latency, fee in scenarios:
            data,filled,values=study.replay(paths,d,menu.loc[ids],fractions,latency,fee)
            key=data[data.entry_mode.eq(cfg["mode"])][["origin_id","entry_id","side","entry_status","risk_unit"]]
            frame=origins.merge(key,on="origin_id",how="left",validate="one_to_one")
            frame["date"],frame["latency"],frame["fee"]=d,latency,fee
            for role,(frac,rule) in spec["roles"].items():
                raw=values[:,fractions.index(frac),ids.index(rule)]
                result=pd.DataFrame(raw,columns=engine.RESULT).assign(entry_id=filled.entry_id.to_numpy())
                sub=frame.merge(result,on="entry_id",how="left",validate="many_to_one")
                # Eligible but no order fill and ineligible slots are observed flat; incomplete remains missing.
                flat=sub.entry_status.isna()|sub.entry_status.isin([0,3])
                sub.loc[flat,["known","net","mae","giveback"]]=[1,0,0,0]
                sub["known"]=sub.known.fillna(0).astype(bool)
                sub["role"]=role
                all_rows.append(sub)
    rows=pd.concat(all_rows,ignore_index=True)
    rows.to_parquet(out/"evaluation_ledger.parquet",index=False)
    idx=["date","latency","fee","origin_id"]
    hard=rows[rows.role.eq("matched_hard")][idx+["net","mae","giveback"]]
    paired=rows.merge(hard,on=idx,suffixes=("","_hard"),validate="many_to_one")
    paired["delta"]=paired.net-paired.net_hard
    paired["unknown"]=~paired.known
    paired["strict"]=paired.net.ge(.50*paired.risk_unit-1e-6)&paired.mae.le(.75*paired.risk_unit+1e-6)&paired.giveback.le(paired.risk_unit+1e-6)
    paired["favorable"]=paired.net.gt(1e-6)&paired.mae.le(1.5*paired.risk_unit+1e-6)&paired.giveback.le(2*paired.risk_unit+1e-6)
    paired["filled"]=paired.entry_status.eq(1)
    paired["amended"]=paired.amendments.gt(0)
    daily=paired.groupby(["date","role","latency","fee"],as_index=False).agg(
        slots=("origin_id","size"),filled=("filled","sum"),known=("known","sum"),unknown=("unknown","sum"),
        known_net=("net","sum"),pairs=("delta","count"),delta=("delta","sum"),amended=("amended","sum"),
        strict=("strict","sum"),favorable=("favorable","sum"))
    daily.to_csv(out/"evaluation_by_day.csv",index=False)
    summary=[]
    for (role,latency,fee),g in daily.groupby(["role","latency","fee"]):
        x=g.delta.to_numpy()
        rng=np.random.default_rng(1234)
        bootstrap=x[rng.integers(0,len(x),(10000,len(x)))].sum(1)
        sums=g.select_dtypes("number").drop(columns=["latency","fee"]).sum().to_dict()
        summary.append(dict(role=role,latency=latency,fee=fee,**sums,days=len(x),
                            delta_lo=float(np.quantile(bootstrap,.025)),delta_hi=float(np.quantile(bootstrap,.975))))
    pd.DataFrame(summary).to_csv(out/"evaluation_summary.csv",index=False)
    write_json(receipt,{"protocol":sha256(out/"evaluation_protocol.json"),"summary":sha256(out/"evaluation_summary.csv"),
                        "ledger":sha256(out/"evaluation_ledger.parquet"),"days":len(dates)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path);p.add_argument("upstream",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();evaluate(a.paths,a.upstream,a.out)
