"""Paired evaluation of the optional future client against committed and flat alternatives."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import seeded,write_json
from .quote_null_report import interval,resampled_days
from .rotation_data import CFG
from .rotation_report import summary


def run(base,out):
    opt=base/"optional"
    manifest=json.loads((opt/"protocol.json").read_text())
    assert json.loads((opt/"receipt.json").read_text())["status"]=="COMPLETE"
    results=[];ceilings=[];val=[]
    for world in manifest["worlds"]:
        d=opt/"worlds"/world
        results.append(pd.read_parquet(d/"accounts.parquet"))
        ceilings.append(pd.read_parquet(d/"joint_ceiling.parquet"))
        val.append(pd.read_csv(d/"folds.csv").assign(world=world))
    df=pd.concat(results,ignore_index=True)
    cf=pd.concat(ceilings,ignore_index=True)
    metrics=[]; contrasts=[];byworld={};bounds=[]
    for (world,cost),a in df.groupby(["world","cost"]):
        by_role={}
        for role,acct in a.groupby("role"):
            metrics.append(dict(world=world,cost=cost,role=role,**summary(acct)))
            by_role[role]=acct.set_index(["date","gid"]).sort_index()
        pairs={"full_vs_cash":("full","cash"),"full_probe_vs_cash":("full_active_probe","cash"),
               "mandatory_vs_first":("mandatory","first_center"),
               "mandatory_probe_vs_first":("mandatory_active_probe","first_center"),
               "teacher_vs_cash":("teacher","cash"),"mandatory_teacher_vs_first":("mandatory_teacher","first_center"),
               "real_transfer_full_vs_cash":("real_transfer_full","cash"),
               "real_transfer_mandatory_vs_first":("real_transfer_mandatory","first_center")}
        for role in ("full","mandatory","full_active_probe","mandatory_active_probe"):
            for alt in ("center_only","far_only","no_retire"):
                if role+"_"+alt in by_role: pairs[role+"_vs_"+alt]=(role,role+"_"+alt)
        for label,(lhs,rhs) in pairs.items():
            l=by_role[lhs];r=by_role[rhs]
            if not l.index.equals(r.index): raise ValueError("Nonmatching capital schedule")
            ok=(l.known==1)&(r.known==1)
            paired=pd.DataFrame(dict(delta=(l.banked_net-r.banked_net).where(ok),
                                     dd=(l.drawdown-r.drawdown).where(ok),
                                     penalized=l.banked_net-r.banked_net-l.risk*(l.known==0)+r.risk*(r.known==0)))
            byworld[world,cost,label]=paired
            for metric in paired:
                day=paired[metric].groupby(level=0).mean()
                ix=resampled_days(len(day),2000,5)
                mu,lo,hi=interval(day.to_numpy()[None,:],ix)
                contrasts.append(dict(world=world,cost=cost,contrast=label,metric=metric,
                                      known=int(paired[metric].notna().sum()),effect=mu,lo=lo,hi=hi))
    nulls=[]
    for w,cost,label in byworld:
        if w!="real":continue
        for b in CFG["null_blocks"]:
            worlds=[f"b{b:03d}_s{s:03d}" for s in CFG["seeds"]]
            if not all((w,cost,label) in byworld for w in worlds):continue
            for metric in ("delta","dd"):
                panels=[];counts=[]
                for w in worlds:
                    a=byworld["real",cost,label][metric]-byworld[w,cost,label][metric]
                    panels.append(a.groupby(level=0).mean().to_numpy());counts.append(int(a.notna().sum()))
                panel=np.vstack(panels)
                ix=resampled_days(panel.shape[1],2000,5)
                seeds=seeded("rotation-option-null",b,label).integers(0,len(worlds),size=(len(ix),len(worlds)))
                mu,lo,hi=interval(panel,ix,seeds)
                nulls.append(dict(cost=cost,label=label,metric=metric,block=b,real_minus_null=mu,lo=lo,hi=hi,
                                  common_slots_min=min(counts),common_slots_max=max(counts)))
    for (world,cost),a in cf.groupby(["world","cost"]):
        for scope,k in (("all",a),("full",a[a.eligible&a.full_tape]),("partial",a[a.eligible&~a.full_tape])):
            bounds.append(dict(world=world,cost=cost,scope=scope,slots=len(k),
                               retrospective_net=float(k.peak_hindsight_net.sum()),positive_1=int((k.positive_intervals>=1).sum()),
                               positive_2=int((k.positive_intervals>=2).sum()),positive_3=int((k.positive_intervals>=3).sum()),
                               positive_4=int((k.positive_intervals>=4).sum())))
    facts=pd.read_parquet(opt/"worlds"/"real"/"decisions.parquet")
    actions=(facts.groupby(["cost","role","action"]).size().rename("state_count").reset_index())
    out.mkdir(parents=True,exist_ok=True)
    tables={"accounts":pd.DataFrame(metrics),"paired":pd.DataFrame(contrasts),"market_minus_null":pd.DataFrame(nulls),
            "joint_ceiling":pd.DataFrame(bounds),"real_decision_counts":actions,"rolling_validation":pd.concat(val)}
    hashes={}
    for name,d in tables.items():
        fname=name+".csv";d.to_csv(out/fname,index=False);hashes[fname]=sha256(out/fname)
    write_json(out/"receipt.json",dict(source=sha256(opt/"receipt.json"),code=sha256(Path(__file__)),hashes=hashes))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("base",type=Path);a.add_argument("out",type=Path)
    args=a.parse_args();run(args.base,args.out)
