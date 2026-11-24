"""Development-support sensitivity and matched-action-frequency controls for the 5-day spot quote experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import spot_depth_learning as learner
from .build import sha256,write_json


def run(train_x,train_y,test_x,test_y,study,out):
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"protocol.json",dict(primary=sha256(study/"seal.json"),posthoc=True,source=sha256(Path(__file__)),
                rule="after original economics, diagnostically relax earlier-fold minimum known fills/dates to 1/1,5/2,10/2,20/4,30/5. Fit only old dates, re-use August for description. No change to original decisions.",
                matched="rotate sealed actions within each August date, time phase and exact observable geometry availability; preserve attempt count and full action histogram. Outcomes opened after secondary choices locked."))
    rank=pd.read_csv(study/"ranking.csv")
    a=learner.dataset(train_x,train_y);x=learner.dataset(test_x)
    ix=np.arange(len(x["date"]));choices=pd.read_parquet(study/"actions.parquet")[["date","stamp","forced"]].copy()
    frozen=[];models={}
    for fills,ds in [(1,1),(5,2),(10,2),(20,4),(30,5)]:
        role=f"support_{fills}_{ds}";pool=rank[rank.margin.ge(0)&rank.fills.ge(fills)&rank.days.ge(ds)]
        if not len(pool) or pool.iloc[0].score<=0:
            choices[role]=-1;frozen.append(dict(role=role,spec=-1,fills=0));continue
        row=pool.iloc[0];j=int(row.spec)
        if j not in models:models[j]=learner.fit(a,np.arange(len(a["date"])),learner.SPECS[j])
        scores=learner.predict(models[j],x,ix,learner.SPECS[j])
        choices[role]=learner.pick(scores,row.margin)
        frozen.append(dict(role=role,spec=j,fills=int(row.fills),days=int(row.days),oof_net=row.net,margin=row.margin))
    choices.to_parquet(out/"sealed_choices.parquet",index=False)
    write_json(out/"seal.json",dict(choices=sha256(out/"sealed_choices.parquet"),selection=frozen))
    y=learner.dataset(test_x,test_y)
    if not np.array_equal(y["t"],choices.stamp):raise ValueError("Mismatched spot test clocks")
    avail=learner.masks(x,ix)
    # Geometry availability only has four degrees of freedom (the remaining arms are execution variants).
    unique=np.packbits(avail,axis=1);key=[bytes(v) for v in unique]
    phase=((x["t"]//(60*10**9)-15)//6)%2
    pools=pd.DataFrame(dict(day=x["date"],phase=phase,mask=key)).groupby(["day","phase","mask"],sort=False).indices
    stats=[];distributions=[]
    for method in choices.columns[2:]:
        ac=choices[method].to_numpy();orig=learner.ledger(y,ix,ac);rng=np.random.default_rng(824)
        for (day,ph),z in orig.groupby(["date","phase"]):
            stats.append(dict(role=method,date=day,phase=ph,orders=int(z.order.sum()),fills=int(z.complete.sum()),
                              unknown=int(z.unknown.sum()),net=z.net.sum(),strict=int(z.strict.sum()),favorable=int(z.favorable.sum())))
        for seed in range(250):
            alt=ac.copy()
            for grp in pools.values():
                if len(grp)>1:alt[grp]=rng.permutation(ac[grp])
            if not avail[ix[alt>=0],alt[alt>=0]].all():raise AssertionError("Donated nonexistent geometry")
            selected=y["y"][ix,np.maximum(0,alt)];sent=alt>=0
            for ph in [0,1]:
                choose=sent&(phase==ph)
                distributions.append(dict(role=method,seed=seed,phase=ph,orders=int(choose.sum()),fills=int((selected[choose,0]==1).sum()),
                                     unknown=int((selected[choose,0]==2).sum()),net=float(np.nansum(selected[choose,1]))))
    actual=pd.DataFrame(stats);placebo=pd.DataFrame(distributions)
    actual.to_csv(out/"days.csv",index=False);placebo.to_csv(out/"donors.csv",index=False)
    s=actual.groupby(["role","phase"])[["orders","fills","unknown","net","strict","favorable"]].sum().reset_index()
    for col in ("net","fills"):
        q=placebo.groupby(["role","phase"])[col].quantile([.025,.5,.975]).unstack()
        q.columns=[f"donor_{col}_{name}" for name in ["lo","med","hi"]]
        s=s.merge(q,on=["role","phase"],validate="one_to_one")
    s.to_csv(out/"activity_control.csv",index=False)
    write_json(out/"receipt.json",dict(seal=sha256(out/"seal.json"),results=sha256(out/"activity_control.csv"),
              note="Conditional action randomization; unknown count reported separately, no absolute-trading inference from 5 dates."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["train_x","train_y","test_x","test_y","study","out"]:p.add_argument(k,type=Path)
    a=p.parse_args();run(a.train_x,a.train_y,a.test_x,a.test_y,a.study,a.out)
