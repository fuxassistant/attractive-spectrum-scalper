"""Post-hoc diagnostic: require prior out-of-fold evidence for this particular proposed guard."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import write_json
from .stop_frontier import economic,matrices,policy_actions


def main():
    p=argparse.ArgumentParser();p.add_argument("study",type=Path);a=p.parse_args();run=a.study/"stop_frontier_v1"
    cfg=json.loads((run/"protocol.json").read_text());registered=json.loads((run/"report.json").read_text())["chosen"]["all"]
    family=registered.split("/")[0]
    x=pd.read_parquet(a.study/"stop_v1/states.parquet").sort_values(["date","entry_id"]).reset_index(drop=True)
    y=pd.read_parquet(a.study/"stop_v1/payoffs.parquet");m=matrices(y,x,cfg["actions"])
    f=pd.read_parquet(run/"oof_predictions.parquet",filters=[("family","=",family)])
    values=np.stack([f.pivot(index="entry_id",columns="guard",values=k).reindex(index=x.entry_id,
                        columns=cfg["actions"][1:]).to_numpy() for k in ("cash_R","extra_R","tail_prob","change_prob")],axis=-1)
    prior=policy_actions(x,{family:values},cfg)[registered]
    dates=json.loads((a.study/"stop_v1/receipt.json").read_text())["dates"];ed=[d for d in dates if d>="2026-03-01"]
    rows=[];acts={registered:prior}
    for minimum in (5,10):
        checked=np.zeros(len(x),int)
        for i in range(0,len(ed),5):
            block=ed[i:i+5];use=(x.date>="2026-02-01")&(x.date<block[0])&x.canonical&m["known"]
            for j in range(1,len(cfg["actions"])):
                ids=np.flatnonzero(use&(prior==j))
                changed=np.abs(m["net"][ids,j]-m["net"][ids,0])>.05+1e-8
                n=int(changed.sum());days=x.iloc[ids[changed]].date.nunique()
                allowed=(n>=minimum and days>=3)
                if allowed:checked[x.date.isin(block)&(prior==j)]=j
                rows.append(dict(fit_before=block[0],min_changed=minimum,action=cfg["actions"][j],requests=len(ids),
                                 changed=n,changed_days=days,allow=allowed))
        acts[f"arm_changed_{minimum}"]=checked
    out=run/"support_diagnostic";out.mkdir(exist_ok=False)
    score=economic(x,m,acts,ed,cfg);score.to_csv(out/"evaluation.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"arm_support.csv",index=False)
    write_json(out/"method.json",dict(status="POST_HOC",best=registered,rules=[5,10],
               chronology="Calendar/phase fixed previously; aggregate and risk results of March-April were already examined. Each exact guard separately must have changed 5 or 10 outcomes on at least 3 distinct earlier true OOF days. Vetoed actions revert to hard."))


if __name__=="__main__":main()
