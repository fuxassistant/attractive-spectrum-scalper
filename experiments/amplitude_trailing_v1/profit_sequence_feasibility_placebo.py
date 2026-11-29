"""Pre-March negative controls for pruning: preserve each gate's menu size or each session/geometry's arm frequencies."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from . import profit_sequence_model as M
from .profit_sequence_data import DEST,KEY,ORDERS,save_json


def audit(root,reps=199):
    out=root/"development_feasibility"
    g=pd.read_parquet(out/"feasible_gates.parquet")
    raw=M.read_raw(g)
    known=np.isfinite(raw).all((1,2))
    g=g.loc[known].reset_index(drop=True)
    raw=raw[known]
    true=g[["can_"+k for k in ORDERS]].to_numpy()
    cash=raw[:,:,0].astype(float)
    best=cash.max(1)
    differ=np.any(np.abs(raw-raw[:,[0]])>2e-6,axis=2)
    groups=list(g.groupby(["date","scale_s","side","target_frac"],sort=False).indices.values())
    def evaluate(mask,name,seed):
        if not mask[:,0].all() or mask.sum()!=true.sum():
            raise ValueError("Placebo changed hard availability or total menu size")
        reduced=np.max(np.where(mask,cash,-np.inf),axis=1)
        lost=best-reduced
        return dict(control=name,seed=seed,excluded=int((~mask).sum()),witnessed_contradictions=int((~mask&differ).sum()),
            harmed_oracle_gates=int((lost>1e-5).sum()),lost_oracle_usd=float(lost.sum()),lost_oracle_per_gate=float(lost.mean()))
    records=[evaluate(true,"real_geometry",0)]
    ranks=np.arange(len(ORDERS)-1)[None,:]
    number=true[:,1:].sum(1)
    for seed in range(reps):
        rng=np.random.default_rng(516000+seed)
        # Same number of choices at each actual gate; destroy which rule is physically excluded.
        order=np.argsort(rng.random((len(g),len(ORDERS)-1)),axis=1)
        m=np.ones_like(true)
        m[:,1:]=np.take_along_axis(ranks<number[:,None],np.argsort(order,axis=1),axis=1)
        records.append(evaluate(m,"same_menu_size",seed))
        # Preserve complete mask vectors and each arm's frequency inside session, side, scale and target.
        m=true.copy()
        for ix in groups:
            if len(ix)>1:
                m[ix]=true[np.roll(ix,int(rng.integers(0,len(ix))))]
        records.append(evaluate(m,"same_arm_frequencies",seed))
    z=pd.DataFrame(records)
    z.to_csv(out/"pruning_placebo_seeds.csv",index=False)
    z.groupby("control").agg(replicates=("seed","size"),same_exclusions=("excluded","mean"),
        harmful_exclusions=("witnessed_contradictions","median"),oracle_gates_lost=("harmed_oracle_gates","median"),
        mean_cash_lost_per_gate=("lost_oracle_per_gate","mean"),q025=("lost_oracle_per_gate",lambda s:s.quantile(.025)),
        q975=("lost_oracle_per_gate",lambda s:s.quantile(.975))).to_csv(out/"pruning_placebo.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--replicates",type=int,default=199)
    a=p.parse_args()
    audit(a.root,a.replicates)
