"""Shuffle both permission and sign within predeclared calendar/mechanic cells on the fixed real queue."""
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import block_weights,interval,geometry_gate


HERE=Path(__file__).resolve().parent


def main():
    all_rows=pd.read_parquet(HERE/"rows.parquet");all_rows["geom_gate"]=geometry_gate(all_rows)
    d=all_rows[all_rows.fold_id.ge(0)].copy().reset_index(drop=True)
    z=pd.read_parquet(HERE/"forecasts.parquet")
    weights=block_weights();out=[]
    for (arch,seed,target),g in z.groupby(["arch","seed","target"]):
        p=g.set_index("origin_id").loc[d.origin_id]
        for head,side,own in [("classifier",np.where(p.p_side>=.5,1,-1),p.ask_side.to_numpy()),
                              ("money",np.where(p.gross_est>=0,1,-1),p.ask_money.to_numpy())]:
            for scenario,gate in [("own_prior_q80",own),("same_geometry_gate",d.geom_gate.to_numpy())]:
                act=np.where(gate,side,0)
                k=d[["fold_id","scale","confirmation","session_bucket","real_follow","real_opp"]].copy()
                k["buy"]=(act==1).astype(float);k["sell"]=(act==-1).astype(float)
                strata=k.groupby(["fold_id","scale","confirmation","session_bucket"],sort=False)
                prob=strata[["buy","sell"]].transform("mean")
                valid=k.real_follow.notna().to_numpy();known=gate&valid
                net=np.where(act==1,k.real_follow,np.where(act==-1,k.real_opp,0.))
                expected=prob.buy*k.real_follow+prob.sell*k.real_opp
                expected_known=((prob.buy+prob.sell)*valid).sum()
                v=pd.DataFrame(dict(fold_id=k.fold_id,real=net,null=expected)).groupby("fold_id").sum().reindex(range(44),fill_value=0)
                diff=(v.real-v.null).to_numpy();lo,hi=interval(diff,weights)
                out.append(dict(arch=arch,seed=seed,target=target,head=head,scenario=scenario,asked=gate.sum(),known=known.sum(),
                    expected_known=expected_known,observed=v.real.sum(),random_same_activity_side=v.null.sum(),
                    improvement=diff.sum(),lo=lo,hi=hi,first_22=v.real.iloc[:22].sum(),last_22=v.real.iloc[22:].sum()))
    pd.DataFrame(out).to_csv(HERE/"activity_null.csv",index=False)
    print(len(out),"activity and side controls")


if __name__=="__main__":main()
