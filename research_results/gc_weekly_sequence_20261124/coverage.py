"""Past-score quantiles keep decision activity interpretable when side probabilities shrink."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"evaluation"))
import evaluate


def main():
    ledger=pd.read_parquet(HERE/"evaluation/ledger.parquet")
    economics=[]
    gates=[]
    for family,name in [("lstm","base"),("mamba","mamba_core")]:
        p=pd.read_parquet(HERE/family/"predictions.parquet",
             columns=["origin_id","variant","p_follow","ev_follow","ev_invert","fold_id"])
        g=ledger.merge(p[p.variant==name],on="origin_id",validate="one_to_one")
        assert g.fold_id.nunique()==44
        g["conf"]=abs(g.p_follow-.5)
        g["money"]=np.maximum(g.ev_follow,g.ev_invert)
        for score in ["conf","money"]:
            rank=g[score].to_numpy()
            side=np.where(g.p_follow>=.5,1,-1) if score=="conf" else np.where(g.ev_follow>=g.ev_invert,1,-1)
            for target in [.25,.5,.75]:
                action=np.zeros(len(g),np.int8)
                for j in range(44):
                    current=g.fold_id.eq(j)
                    past=g[g.fold_id.between(max(0,j-4),j-1)]
                    if len(past):
                        per=past.groupby("base")[score].quantile(1.-target)
                        bound=g.loc[current,"base"].map(per).to_numpy()
                        eligible=rank[current]>=bound
                    else:
                        # No earlier sequence of OOF scores at start of external evaluation:
                        # deterministic full participation for this first block, explicit below.
                        eligible=np.ones(current.sum(),bool)
                    action[current]=np.where(eligible,side[current],0)
                    gates.append(dict(family=family,score=score,target=target,fold=j,
                        previous_n=len(past),opportunities=current.sum(),admitted=eligible.sum()))
                common=g.common.to_numpy()
                evaluate.summarize(g[common],action[common],family,"common",f"{score}_{target:.2f}",economics)
    pd.DataFrame(economics).to_parquet(HERE/"coverage_economics.parquet",index=False)
    pd.DataFrame(gates).to_csv(HERE/"coverage_gates.csv",index=False)


if __name__=="__main__": main()
