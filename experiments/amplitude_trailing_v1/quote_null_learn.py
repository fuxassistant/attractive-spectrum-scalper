"""Identical-budget walk-forward selection on real, block-sign and sensitivity worlds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import HERE, write_json

NAMES=["hard","fast","balanced","breakeven","delayed"]
TRIGGERS=["touch","reclaim"]
TARGETS=[.5,1.5]
CONTRACTS=[f"{m}_{f:.2f}_{p}" for m in TRIGGERS for f in TARGETS for p in NAMES]
ANCHOR=15  # reclaim, extended target, hard.
LATENCIES=[100,250]
COLUMNS=["date","world","decision_ns","eligible","iterations","width","position_frac",
         "path_efficiency","width_change_frac","center_shift_frac"]


def read_day(folder,fields,synthetic=False,with_outcomes=True):
    cols=COLUMNS+(["synthetic_busy","synthetic_reversal"] if synthetic else [])
    x=pd.read_parquet(folder/"origins.parquet",columns=cols).sort_values(["world","decision_ns"]).reset_index(drop=True)
    if not with_outcomes:
        return x,None
    p=folder/"exits.parquet"
    a=np.zeros((len(x),2,20,len(fields)))
    seen=np.zeros((len(x),2,4),dtype=bool)
    if p.exists():
        columns=["world","origin_ns","mode","target_fraction","latency"]+[f"{f}_{n}" for f in fields for n in NAMES]
        y=pd.read_parquet(p,columns=columns)
        idx=pd.MultiIndex.from_frame(x[["world","decision_ns"]])
        yi=idx.get_indexer(pd.MultiIndex.from_frame(y[["world","origin_ns"]]))
        itrig=y["mode"].map(dict(zip(TRIGGERS,[0,1]))).to_numpy(dtype=int)
        tgt=y.target_fraction.map(dict(zip(TARGETS,[0,1]))).to_numpy(dtype=int)
        lat=y.latency.map(dict(zip(LATENCIES,[0,1]))).to_numpy(dtype=int)
        arm=itrig*2+tgt
        if np.any(yi<0) or y.duplicated(["world","origin_ns","mode","target_fraction","latency"]).any():
            raise ValueError("Invalid exit keys")
        seen[yi,lat,arm]=True
        for k,field in enumerate(fields):
            for j,name in enumerate(NAMES):
                a[yi,lat,arm*5+j,k]=y[field+"_"+name].to_numpy()
    if np.any(seen!=x.eligible.to_numpy()[:,None,None]):
        raise ValueError("Each eligible start requires every arm and latency")
    return x,a


def read_panel(base,dates,synthetic,fields=("net",),with_outcomes=True):
    frames=[]
    arrays=[]
    for date in dates:
        x,a=read_day(base/"days"/date,fields,synthetic,with_outcomes)
        frames.append(x)
        if a is not None:
            arrays.append(a)
    return pd.concat(frames,ignore_index=True),np.concatenate(arrays) if arrays else None


def cells(x,kind):
    cycles=np.clip(x.iterations.fillna(0).to_numpy(dtype=int),0,3)
    if kind.startswith("cycles"):
        return cycles
    if kind.startswith("shape"):
        width=np.searchsorted([2,6],x.width.fillna(0).to_numpy(),side="left")
        edge=(np.abs(x.position_frac.fillna(.5).to_numpy()-.5)>.30).astype(int)
        return (cycles*3+width)*2+edge
    return np.zeros(len(x),dtype=int)


def risk(x):
    return np.maximum(.50,.25*x.width.fillna(0).to_numpy())


def utility(raw,family):
    if family=="full":
        return np.column_stack([np.zeros(len(raw)),raw])
    a=raw[:,ANCHOR:ANCHOR+5]-raw[:,ANCHOR,None]
    a[:,0]=0.  # Relative value of the identical hard-stop controller.
    return a


def fit(x,y,kind):
    if kind=="base":
        return {"global":0,"cells":{}}
    keep=x.eligible.to_numpy()
    keys=cells(x,kind)[keep]
    z=np.where(np.isfinite(y),y/risk(x)[:,None],-1.).clip(-4.,4.)[keep]
    if not len(z):
        return {"global":0,"cells":{}}
    pooled=z.mean(axis=0)
    record={"global":int(pooled.argmax()),"cells":{}}
    if kind=="pooled":
        return record
    weight=32 if kind.endswith("32") else 128
    for k in np.unique(keys):
        subset=z[keys==k]
        shrunken=(subset.sum(axis=0)+weight*pooled)/(len(subset)+weight)
        record["cells"][str(k)]=int(shrunken.argmax())
    return record


def apply(x,kind,model):
    keys=cells(x,kind)
    chosen=np.full(len(x),model["global"],dtype=np.int16)
    for k,arm in model["cells"].items():
        chosen[keys==int(k)]=arm
    chosen[~x.eligible.to_numpy()]=0
    return chosen


def train_stage(base,out,dates,synthetic):
    cfg=json.loads((HERE/"quote_null_learn.json").read_text())
    kinds=cfg["controller_classes"]
    x,raw=read_panel(base,dates,synthetic)
    raw=raw[:,0,:,0]
    records=[]
    book={}
    for world,ix in x.groupby("world").indices.items():
        xx=x.iloc[ix].reset_index(drop=True)
        months=xx.date.str[:7].to_numpy()
        book[world]={}
        for family in ("full","exit"):
            values=utility(raw[ix],family)
            by_kind=[]
            for kind in kinds:
                scores=[]
                for month in ("2025-12","2026-01","2026-02"):
                    tr=months<month; sel=months==month
                    m=fit(xx.loc[tr],values[tr],kind)
                    ar=apply(xx.loc[sel],kind,m)
                    v=values[sel][np.arange(sel.sum()),ar]
                    adjusted=np.where(np.isfinite(v),v,-risk(xx.loc[sel]))
                    score=float(adjusted.mean())
                    scores.append(score)
                    records.append(dict(world=world,family=family,kind=kind,month=month,
                                        score=score,unknown=int(np.isnan(v).sum()),
                                        nonbase=int((ar>0).sum()),scheduled=len(ar)))
                by_kind.append(np.mean(scores))
            best=kinds[int(np.argmax(by_kind))]
            book[world][family]=dict(kind=best,model=fit(xx,values,best),cv=float(max(by_kind)))
    pd.DataFrame(records).to_csv(out/"rolling_validation.csv",index=False)
    write_json(out/"freeze.json",dict(books=book,training_dates=dates,config=cfg,
               source_sha256=sha256(Path(__file__)),cfg_sha256=sha256(HERE/"quote_null_learn.json")))
    return book


def run(base,out,synthetic):
    out.mkdir(parents=True,exist_ok=False)
    dates=sorted(p.name for p in (base/"days").iterdir() if (p/"receipt.json").exists() or (
                 synthetic and (p/"origins.parquet").exists()))
    if len(dates)!=143 or not (base/"receipt.json").is_file():
        raise ValueError("Expected finalized 143-date corpus")
    receipt=json.loads((base/"receipt.json").read_text())
    if receipt["status"]!="COMPLETE" or sorted(item["date"] for item in receipt["days"])!=dates:
        raise ValueError("Date registry and completed receipt disagree")
    for item in receipt["days"]:
        for name,digest in item["sha256"].items():
            if sha256(base/"days"/item["date"]/name)!=digest:
                raise ValueError(f"Changed day table: {item['date']} / {name}")
    write_json(out/"arm_catalog.json",dict(full=["CASH",*CONTRACTS],
                                          exit=CONTRACTS[ANCHOR:ANCHOR+5]))
    dev=[d for d in dates if d<"2026-03-01"]
    test=[d for d in dates if d>="2026-03-01"]
    book=train_stage(base,out,dev,synthetic)
    states,_=read_panel(base,test,synthetic,with_outcomes=False)
    policies=states[["world","date","decision_ns","eligible"]].copy()
    for family in ("full","exit"):
        arms=np.zeros(len(states),dtype=np.int16)
        for world,ix in states.groupby("world").indices.items():
            m=book[world][family]
            arms[ix]=apply(states.iloc[ix],m["kind"],m["model"])
        policies[family+"_arm"]=arms
    policies.to_parquet(out/"sealed_eval_decisions.parquet",index=False,compression="zstd")
    anchor_world="planted" if synthetic else "real"
    cross=[]
    for recipient,ix in states.groupby("world").indices.items():
        donors=sorted(book) if recipient==anchor_world else [anchor_world]
        for donor in donors:
            part=states.iloc[ix][["world","date","decision_ns"]].copy()
            part["donor"]=donor
            for family in ("full","exit"):
                fitted=book[donor][family]
                part[family+"_arm"]=apply(states.iloc[ix],fitted["kind"],fitted["model"])
            cross.append(part)
    transfers=pd.concat(cross,ignore_index=True)
    transfers.to_parquet(out/"sealed_transfers.parquet",index=False,compression="zstd")
    write_json(out/"seal.json",dict(freeze=sha256(out/"freeze.json"),
               decisions=sha256(out/"sealed_eval_decisions.parquet"),
               transfers=sha256(out/"sealed_transfers.parquet"),dates=test))
    x,raw=read_panel(base,test,synthetic)
    if not x[["world","date","decision_ns"]].equals(policies[["world","date","decision_ns"]]):
        raise ValueError("Decision keys shifted in replay")
    results=[]
    for (world,date),ix in states.groupby(["world","date"]).indices.items():
        for latno,lat in enumerate(LATENCIES):
            pnl=raw[ix,latno,:,0]
            for family in ("full","exit"):
                ar=policies[family+"_arm"].to_numpy()[ix]
                val=utility(pnl,family)[np.arange(len(ix)),ar]
                actual=val if family=="full" else pnl[np.arange(len(ix)),ANCHOR+ar]
                results.append(dict(world=world,date=date,latency=lat,family=family,
                                    n=len(ix),eligible=int(states.eligible.to_numpy()[ix].sum()),
                                    nonbase=int((ar>0).sum()),unknown=int(np.isnan(actual).sum()),
                                    known_value=float(np.nansum(val)),known_net=float(np.nansum(actual)),
                                    censored_penalty_net=float(np.where(np.isfinite(actual),actual,-risk(states.iloc[ix])).sum())))
    pd.DataFrame(results).to_csv(out/"eval_day_accounts.csv",index=False)
    x_index=pd.MultiIndex.from_frame(states[["world","decision_ns"]])
    cross_results=[]
    for (recipient,donor,date),part in transfers.groupby(["world","donor","date"],sort=False):
        ix=x_index.get_indexer(pd.MultiIndex.from_frame(part[["world","decision_ns"]]))
        if (ix<0).any():
            raise ValueError("Unknown transfer origin")
        for li,lat in enumerate(LATENCIES):
            pv=raw[ix,li,:,0]
            for family in ("full","exit"):
                ar=part[family+"_arm"].to_numpy()
                val=utility(pv,family)[np.arange(len(ar)),ar]
                cross_results.append(dict(donor=donor,recipient=recipient,date=date,family=family,latency=lat,
                    n=len(ar),nonbase=int((ar>0).sum()),unknown=int(np.isnan(val).sum()),
                    known_value=float(np.nansum(val))))
    pd.DataFrame(cross_results).to_csv(out/"transfer_eval_days.csv",index=False)
    write_json(out/"receipt.json",dict(status="COMPLETE",source=sha256(base/"receipt.json"),
               files={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--synthetic",action="store_true")
    args=parser.parse_args()
    run(args.base,args.out,args.synthetic)
