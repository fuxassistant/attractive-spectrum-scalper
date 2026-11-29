"""Seal forecasts made from decision-only September input before importing outcomes."""
import argparse
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from .dataset import DayView,OUT,RES,ROOT
from .evaluate import evaluate_files
from .train import Model,Normalizer,SCORES,encoded_score,prepare,predict


FWD=RES/"sixhour_forward"
SEALED=OUT/"prospective_seal.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decision_only():
    visits=pd.read_parquet(FWD/"inputs/contact_stream.parquet").query("bank=='clock'")
    decisions=pd.read_parquet(FWD/"inputs/decisions.parquet").query("bank=='clock'").copy()
    decisions=decisions.sort_values(["day","signal","id"]).reset_index(drop=True)
    decisions["n"]=1
    decisions["split"]="forward"
    decisions=decisions.rename(columns={"seconds":"elapsed","deadline_ns":"deadline"})
    buckets=[[],[],[]]
    lengths=[]
    for day,g in decisions.groupby("day"):
        view=DayView(day,visits[visits.day==day])
        for r in g.itertuples():
            mid=r.center-r.side*(r.remain+.5)
            snap,lanes=view.encode(r.signal,r.center,r.side,mid)
            for buf,val in zip(buckets,(snap,lanes[0][0],lanes[1][0])): buf.append(val)
            lengths.append((lanes[0][1],lanes[1][1]))
    decisions[["nr","nc"]]=np.asarray(lengths)
    # Empty target columns are never read to derive decisions.
    for col in ["pnl4","pnl_inf","ret"]: decisions[col]=np.nan
    return decisions,dict(zip(["snap","renko","clock"],map(np.asarray,buckets)))


def bundle_model(path,frame,streams):
    archive=torch.load(path,map_location="cpu",weights_only=True)
    norms=[]
    for center,scale in archive["normalizers"]:
        norm=Normalizer.__new__(Normalizer)
        norm.center=np.asarray(center,np.float32);norm.scale=np.asarray(scale,np.float32)
        norms.append(norm)
    data,_=prepare(frame,streams,normalizers=norms)
    models=[]
    for state in archive["states"]:
        model=Model(data,archive["mode"])
        model.load_state_dict(state);models.append(model)
    return models,data


def seal(modes):
    if SEALED.exists(): raise RuntimeError("Seal exists; re-evaluation can use that receipt.")
    torch.set_num_threads(2)
    inputs,streams=decision_only()
    train=pd.read_parquet(OUT/"rows.parquet")
    historical=np.load(OUT/"streams.npz")
    first=np.flatnonzero(train.split.eq("train")&train.n.eq(1))
    all_=np.flatnonzero(train.split.eq("train"))
    files=[];params={}
    for mode in modes:
        path=OUT/(mode+".pt")
        models,bundle=bundle_model(path,inputs,streams)
        _,history=bundle_model(path,train,historical)
        prob=np.mean([predict(m,bundle,np.arange(len(inputs))) for m in models],axis=0)
        out=inputs[["id","day","signal","n","split"]].reset_index(drop=True).join(encoded_score(prob))
        thresholds={}
        for scope,idx in (("first",first),("all",all_)):
            prev=np.mean([predict(m,history,idx) for m in models],axis=0)
            for j,col in enumerate(SCORES):
                for q in [.25,.75]:
                    key=f"{scope}_{col}_q{int(100*q)}"
                    thresholds[key]=float(np.quantile(prev[:,j],q))
                    out[key]=thresholds[key]
        out["mode"]=mode;out["strategy"]="frozen"
        dest=OUT/(mode+"_forward_predictions.parquet")
        out.to_parquet(dest,index=False)
        params[mode]=thresholds
        files.extend([dest,path])
    # Only schemas and outcomes already specified in the registered protocol follow.
    code=ROOT/"experiments/sixhour_sequence"
    files.extend(code/x for x in ["PROTOCOL_RU.md","dataset.py","train.py","evaluate.py","transfer.py","forward_adapt.py"])
    files.extend([FWD/"inputs/decisions.parquet",FWD/"inputs/contact_stream.parquet"])
    files.extend(FWD/"inputs/prints"/(day+".parquet") for day in sorted(inputs.day.unique()))
    receipt=dict(time_utc=datetime.now(timezone.utc).isoformat(),modes=modes,policy="first returned_q25 with cap4, frozen; returned_q75 secondary; daily/weekly GRU/geometry with fixed updates over previous 35 observed sessions",
                 rows=len(inputs),days=inputs.day.nunique(),maturity="strict prior training only",thresholds=params,
                 sha256={str(p.relative_to(ROOT)):sha(p) for p in files})
    SEALED.write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print("sealed",sha(SEALED),len(inputs),flush=True)


def unblind():
    receipt=json.loads(SEALED.read_text())
    for path,digest in receipt["sha256"].items():
        if sha(ROOT/path)!=digest: raise ValueError("Seal mismatch "+path)
    base=pd.read_parquet(FWD/"inputs/decisions.parquet").query("bank=='clock'")[["id","day","signal"]]
    base=base.assign(n=1,split="forward")
    lab=pd.read_parquet(FWD/"outcomes/labels.parquet",columns=["id","returns"]).rename(columns={"returns":"ret"})
    base=base.merge(lab,on="id",validate="one_to_one")
    outcomes=pd.read_parquet(FWD/"outcomes/orders.parquet",columns=["id","cap","gap","pnl","end"])
    for cap,tag in [(4.,"4"),(np.inf,"_inf")]:
        target=outcomes.loc[outcomes.cap.eq(cap)&outcomes.gap.eq(0),["id","pnl","end"]]
        target=target.rename(columns={"pnl":"pnl"+tag,"end":"end"+tag})
        base=base.merge(target,on="id",validate="one_to_one")
    assert len(base)==receipt["rows"]
    base.to_parquet(OUT/"forward_scored_truth.parquet",index=False)
    cal=pd.read_parquet(FWD/"inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    train=pd.read_parquet(OUT/"rows.parquet").query("split=='train'")
    files=[OUT/(m+"_forward_predictions.parquet") for m in receipt["modes"]]
    evaluate_files(files,base,cal,"forward",train)
    print("finished",len(base),len(cal),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["seal","unblind"])
    p.add_argument("--modes",nargs="+",default=["geometry","snapshot","set","gru"])
    a=p.parse_args()
    if a.action=="seal": seal(a.modes)
    else: unblind()
