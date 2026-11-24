"""Seal all three years' X-only decisions before opening any evaluation Y array."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .build import sha256,write_json
from .spot_learn import (controls,digest_features,fixed_actions,predict_model,score,
                        summaries,years_allowed)

YEARS=(2023,2024,2025)
COST_DIRS={.5:"spot_eval_050_v1",.2:"spot_eval_020_v1",.8:"spot_eval_080_v1"}


def now():
    return datetime.now(timezone.utc).isoformat()


def frozen(study):
    cp=study/"checkpoint"
    complete=json.loads((study/"complete.json").read_text())
    if complete["status"]!="FROZEN_PRE_2023" or complete["frozen_sha256"]!=sha256(cp/"frozen.json"):
        raise ValueError("Original pre-2023 learning is not sealed")
    spec=json.loads((cp/"frozen.json").read_text())
    if spec["train_years"]!=list(range(2018,2023)):raise ValueError("Wrong final fit")
    return cp,spec


def seal(study,root,out):
    cp,f=frozen(study);top=out/"signals";top.mkdir(parents=True,exist_ok=True)
    if (top/"receipt.json").exists():
        return validate(top,cp)
    src=root/COST_DIRS[.5];models={}
    for family,v in f["models"].items():
        path=cp/v["file"]
        if sha256(path)!=v["sha256"]:raise ValueError("Model changed")
        models[family]=joblib.load(path)
    records={}
    for year in YEARS:
        meta=years_allowed(src,year,"apply")
        if meta["fee"]!=.5 or meta["actions"]!=f["contracts"]["actions"]:raise ValueError("Wrong decision source")
        # Only these named ZIP members are opened. The Y member and whole-file digest are deliberately deferred.
        with np.load(src/f"{year}.npz",allow_pickle=False) as z:
            minute,x=z["minute"],z["x"]
        actions=fixed_actions(x,f["static"])
        for model in models.values():actions.update(predict_model(model,minute,x,f["config"]))
        names=f["chosen"]["frozen_methods"];data=pd.DataFrame({k:actions[k] for k in names})
        data.insert(0,"minute",minute);dest=top/f"{year}.parquet"
        temp=dest.with_suffix(".partial");data.to_parquet(temp,index=False);temp.replace(dest)
        records[str(year)]=dict(rows=len(minute),actions=names,features_sha256=digest_features(minute,x),signal_sha256=sha256(dest))
    write_json(top/"receipt.json",dict(status="ALL_THREE_X_ONLY_SIGNALS_SEALED",utc=now(),years=records,
                  frozen_sha256=sha256(cp/"frozen.json"),reader_sha256=sha256(Path(__file__))))
    return validate(top,cp)


def validate(top,checkpoint):
    receipt=json.loads((top/"receipt.json").read_text())
    if receipt["status"]!="ALL_THREE_X_ONLY_SIGNALS_SEALED" or set(receipt["years"])!={str(y) for y in YEARS}:
        raise ValueError("A three-year decision receipt is required before scoring")
    if sha256(checkpoint/"frozen.json")!=receipt["frozen_sha256"]:raise ValueError("Frozen model changed")
    for year in YEARS:
        if sha256(top/f"{year}.parquet")!=receipt["years"][str(year)]["signal_sha256"]:raise ValueError("Saved decisions changed")
    return receipt


def evaluate(study,root,out):
    cp,f=frozen(study);top=out/"signals";locked=validate(top,cp)
    if (out/"evaluation_complete.json").exists():raise ValueError("This frozen evaluation was already scored")
    # Before opening any Y, check that all nine independent year/fee tapes and archived specs physically exist.
    metas={}
    for fee,dirname in COST_DIRS.items():
        source=root/dirname
        for year in YEARS:
            meta=years_allowed(source,year,"apply")
            if (not (source/f"{year}.npz").is_file() or meta["fee"]!=fee
                    or meta["actions"]!=f["contracts"]["actions"] or meta["scales"]!=f["contracts"]["scales"]):
                raise ValueError("Incomplete or incompatible stress replay")
        metas[fee]=meta
    annual=[];combined=[];matched=[];reg=[]
    for cost,dirname in COST_DIRS.items():
        source=root/dirname;dest=out/dirname;dest.mkdir(exist_ok=True)
        ds=[]
        for year in YEARS:
            rec=locked["years"][str(year)]
            data=pd.read_parquet(top/f"{year}.parquet");actions={k:data[k].to_numpy() for k in rec["actions"]}
            tape=source/f"{year}.npz"
            with np.load(tape,allow_pickle=False) as z:
                minute,x=z["minute"],z["x"]
                if not np.array_equal(data.minute,minute) or digest_features(minute,x)!=rec["features_sha256"]:
                    raise ValueError("Stress replay changes the decision features")
                y=z["y"].reshape(len(minute),6,18,12)
            d=score(minute,x,y,actions,[cost]);d["year"]=year;ds.append(d)
            s=summaries(d);s["year"]=year;annual.append(s)
            interest={k:actions[k] for k in set([f["chosen"]["primary"],f["chosen"]["active_comparator"],f["chosen"]["full_tree"]])}
            cc,rr=controls(minute,x,y,interest,cost,year);cc["fee"]=cost;rr["fee"]=cost
            matched.append(cc);reg.append(rr)
            observed_sha=sha256(tape)
            if (source/"complete.json").exists() and json.loads((source/"complete.json").read_text())[str(year)]!=observed_sha:
                raise ValueError("Evaluation tape differs from its completion manifest")
            write_json(dest/f"{year}.json",dict(status="SCORED_FIXED",year=year,execution_cost=cost,
                source_sha256=observed_sha,signal_sha256=rec["signal_sha256"],global_seal_sha256=sha256(top/"receipt.json")))
            del y,x
        daily=pd.concat(ds,ignore_index=True);daily.to_parquet(dest/"daily.parquet",index=False)
        combined.append(summaries(daily))
    pd.concat(annual,ignore_index=True).to_csv(out/"yearly.csv",index=False)
    pd.concat(combined,ignore_index=True).to_csv(out/"three_years.csv",index=False)
    pd.concat(matched,ignore_index=True).to_csv(out/"matched_controls.csv",index=False)
    pd.concat(reg,ignore_index=True).to_csv(out/"regimes.csv",index=False)
    write_json(out/"evaluation_complete.json",dict(status="ONE_FROZEN_THREE_YEAR_EVALUATION",
        utc=now(),signal_seal_sha256=sha256(top/"receipt.json"),spec_sha256=locked["frozen_sha256"],
        fees=list(COST_DIRS),years=list(YEARS),frozen_policy=f["chosen"],code_sha256=sha256(Path(__file__))))


def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["seal","score","all"]);p.add_argument("study",type=Path)
    p.add_argument("root",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    if a.mode in ("seal","all"):seal(a.study,a.root,a.out)
    if a.mode in ("score","all"):evaluate(a.study,a.root,a.out)


if __name__=="__main__":main()
