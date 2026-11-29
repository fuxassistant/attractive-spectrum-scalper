"""Freeze two pre-2023 loss forecasts; separately create all three years of X-only decisions."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .build import HERE,sha256,write_json
from .spot_trend_direct import calibrate,target,transform
from .spot_trend_fit import FAMILIES,load_year,one_veto,prepare_blocks,thresholds


PROTOCOL=HERE/"spot_tail_secondary_protocol.json"
KEYS=["phase","side","period","band"]
MODELS=("geometry","full")


def train(source,out):
    out.mkdir(parents=True,exist_ok=False);spec=json.loads(PROTOCOL.read_text());cfg=json.loads((source/"protocol.json").read_text())["cfg"]["model"]
    tr=pd.concat([load_year(source,y) for y in spec["fit_years"]],ignore_index=True);tr=tr[tr.ok]
    cal=load_year(source,spec["calibration_year"]);c=cal[KEYS].copy();meta={}
    with threadpool_limits(limits=1):
        for name in MODELS:
            cols=FAMILIES[name];model=HistGradientBoostingClassifier(**cfg)
            model.fit(tr[cols].to_numpy("f4"),target(tr));before=model.predict_proba(cal[cols].to_numpy("f4"))[:,1]
            theta=calibrate(before[cal.ok],target(cal)[cal.ok]);c[name]=transform(before,theta)
            joblib.dump(model,out/(name+".joblib"),compress=3)
            meta[name]=dict(features=cols,theta=theta.tolist(),model_sha256=sha256(out/(name+".joblib")))
    c.to_parquet(out/"calibration_scores.parquet",index=False,compression="zstd")
    # All hypotheses and thresholds are determined by 2022; feature distribution is descriptive transfer context.
    distribution={k:cal[k].quantile([.01,.1,.5,.9,.99]).to_dict() for k in ("width","atr10","risk")}
    write_json(out/"freeze.json",dict(spec=spec,models=meta,training_rows=len(tr),calibration_rows=len(cal),
        calibration_range=distribution,config=cfg,calibration_sha256=sha256(out/"calibration_scores.parquet"),
        protocol=sha256(PROTOCOL),code_sha256=sha256(Path(__file__)),development_data_receipt=sha256(source/"complete.json")))


def apply(frozen,source,out):
    freeze=json.loads((frozen/"freeze.json").read_text());spec=freeze["spec"]
    if sha256(PROTOCOL)!=freeze["protocol"] or sha256(Path(__file__))!=freeze["code_sha256"]:raise ValueError("Changed protocol or prediction program")
    calfile=frozen/"calibration_scores.parquet"
    if sha256(calfile)!=freeze["calibration_sha256"]:raise ValueError("Calibration reference changed")
    cal=pd.read_parquet(calfile);models={}
    for m in MODELS:
        path=frozen/(m+".joblib")
        if sha256(path)!=freeze["models"][m]["model_sha256"]:raise ValueError("Changed model")
        models[m]=joblib.load(path)
    out.mkdir(exist_ok=False,parents=True);annual=[]
    for yr in spec["forecast_years"]:
        p=source/str(yr);xf=p/"states.parquet";sf=p/"slots.parquet";x=pd.read_parquet(xf);s=pd.read_parquet(sf,columns=["minute","gate"])
        if not x.minute.is_monotonic_increasing or x.minute.duplicated().any() or not np.array_equal(s.loc[s.gate>0,"minute"],x.minute):raise ValueError("Original fixed signal order changed")
        if not pd.to_datetime(x.minute,utc=True,unit="m").dt.year.eq(yr).all():raise ValueError("Unexpected signal year")
        near=x.near_wall.to_numpy(bool);test=x[near].reset_index(drop=True)
        cols=["minute","event","action","side","phase","width","atr10","risk","near_wall"]
        choices=x[cols].copy();choices["year"]=yr;choices["group"]=-1;choices["pos"]=-1;choices["complete"]=False
        g,pos,complete,_=prepare_blocks(test)
        choices.loc[near,"group"]=g;choices.loc[near,"pos"]=pos;choices.loc[near,"complete"]=complete
        with threadpool_limits(limits=1):
            for name,model in models.items():
                mc=freeze["models"][name];X=test[mc["features"]].to_numpy("f4");q=transform(model.predict_proba(X)[:,1],mc["theta"])
                cut=thresholds(cal,cal[name].to_numpy(),test);v=one_veto(q,cut,g,pos)
                if not np.all(np.bincount(g,weights=v)[np.unique(g[complete])]==1):raise ValueError("Unequal fixed budget")
                choices[name+"_p"]=np.nan;choices[name+"_cut"]=np.nan;choices[name+"_veto"]=False
                choices.loc[near,name+"_p"]=q;choices.loc[near,name+"_cut"]=cut;choices.loc[near,name+"_veto"]=v
        choices.to_parquet(out/(str(yr)+".parquet"),index=False,compression="zstd")
        annual.append(dict(year=yr,all_slots=len(s),no_prefix=int((s.gate==-2).sum()),unknown_trigger=int((s.gate==-1).sum()),
            no_signal=int((s.gate==0).sum()),signals=len(choices),near=int(near.sum()),source_x=sha256(xf),source_slots=sha256(sf),
            decisions=sha256(out/(str(yr)+".parquet"))))
    write_json(out/"all_years_sealed.json",dict(status="ALL_2023_25_TWO_FIXED_VETOES_BEFORE_SECONDARY_ECONOMIC_OUTCOMES",
            freeze=sha256(frozen/"freeze.json"),protocol=freeze["protocol"],source_complete=sha256(source/"complete.json"),years=annual))


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="task",required=True)
    a=sub.add_parser("train");a.add_argument("source",type=Path);a.add_argument("out",type=Path)
    a=sub.add_parser("apply");a.add_argument("frozen",type=Path);a.add_argument("source",type=Path);a.add_argument("out",type=Path)
    cmd=p.parse_args()
    if cmd.task=="train":train(cmd.source,cmd.out)
    else:apply(cmd.frozen,cmd.source,cmd.out)


if __name__=="__main__":main()
