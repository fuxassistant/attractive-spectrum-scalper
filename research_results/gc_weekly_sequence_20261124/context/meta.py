"""Past-only decisions to honor or invert the primary model; fixed volume & active controls."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
import evaluate


def prepare():
    ledger=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    dates=json.loads((RUN/"data/folds.json").read_text())
    bank=[]
    for source,name in [("lstm","base"),("mamba","mamba_core")]:
        p=pd.read_parquet(RUN/source/"predictions.parquet",columns=["origin_id","variant","p_follow","fold_id"])
        p=p[p.variant==name]
        assert len(p)==len(ledger) and not p.origin_id.duplicated().any()
        bank.append(p.set_index("origin_id").p_follow.rename(source))
    g=ledger.merge(pd.concat(bank,axis=1),left_on="origin_id",right_index=True,validate="1:1")
    g=g[g.common].copy()
    mapping={f["test_start"]:f["fold_id"] for f in dates}
    g["fold_id"]=g.week.map(mapping)
    g["direction"]=np.where((g.lstm+g.mamba)>=1,1,-1)
    g["agreement"]=(g.lstm.ge(.5)==g.mamba.ge(.5)).astype(int)
    g["vwap"]=np.select([g.o_day_vwap_dist.isna(),g.o_day_vwap_dist.ge(0)],[-1,1],0)
    g["cheap"]=g.x_spread.le(g.scale/4)
    g["edge"]=g.direction*(g.follow-g.opp)/2
    g["cost"]=-(g.follow+g.opp)/2
    return g,dates


def decisions(g,folds):
    rows=[];audit=[]
    for f in folds:
        j=f["fold_id"]
        recent=g[g.fold_id.between(max(0,j-8),j-1)&g.exit_ns.ge(0)&g.exit_ns.lt(f["train_end_ns"])].copy()
        cur=g[g.fold_id==j].copy()
        initial=0 if not len(recent) else recent.edge.clip(-12,12).sum()/(80+len(recent))
        cost=(recent.cost.clip(upper=4).sum()+80*.5)/(80+len(recent))
        cur["skill"]=initial;cur["friction"]=cost
        cur["global_action"]=np.where(initial>=0,1,-1)*cur.direction
        keys=[]
        for key in ["scale","session_bucket","vwap","agreement"]:
            keys.append(key)
            temp=recent[keys].copy()
            temp["es"]=recent.edge.clip(-12,12)
            temp["cs"]=recent.cost.clip(upper=4)
            temp["n"]=1
            summary=temp.groupby(keys,as_index=False)[["es","cs","n"]].sum()
            cur=cur.merge(summary,on=keys,how="left",sort=False)
            n=cur.n.fillna(0)
            cur["skill"]=(cur.es.fillna(0)+80*cur.skill)/(80+n)
            cur["friction"]=(cur.cs.fillna(0)+80*cur.friction)/(80+n)
            cur=cur.drop(columns=["es","cs","n"])
        cur["local_action"]=np.where(cur.skill>=0,1,-1)*cur.direction
        cur["local_gate"]=cur.local_action.where(cur.skill.abs()>cur.friction,0)
        cur["local_cap"]=cur.local_action.where(cur.cheap,0)
        cur["native_cap"]=cur.direction.where(cur.cheap,0)
        cur["opposite"]=-cur.direction
        rows.append(cur)
        audit.append(dict(fold=j,used_through=int(recent.exit_ns.max()) if len(recent) else -1,
                         first_signal=int(cur.signal_ns.min()),known_training=len(recent),
                         global_skill=initial,global_cost=cost,local_invert=(cur.local_action!=cur.direction).sum(),
                         local_abstain=cur.local_gate.eq(0).sum(),offers=len(cur)))
    pd.DataFrame(audit).to_csv(HERE/"meta_cutoffs.csv",index=False)
    return pd.concat(rows,ignore_index=True)


def main():
    g,folds=prepare()
    out=decisions(g,folds)
    economics=[]
    for col in ["direction","opposite","global_action","local_action","local_gate","native_cap","local_cap"]:
        evaluate.summarize(out,out[col].to_numpy(),"ensemble_trailing8","common",col,economics)
    pd.DataFrame(economics).to_parquet(HERE/"meta_economics.parquet",index=False)
    out[["origin_id","week","lstm","mamba","skill","friction","direction","global_action",
         "local_action","local_gate","local_cap","native_cap"]].to_parquet(HERE/"meta_actions.parquet",index=False)
    print("complete",len(out),"common chronological choices",flush=True)


if __name__=="__main__":main()
