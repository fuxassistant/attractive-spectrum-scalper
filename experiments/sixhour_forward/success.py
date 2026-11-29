"""Measure disagreement of physical target, first executable exit and monetary success."""
import numpy as np
import pandas as pd

from .gc_scale import DEST


def run():
    f=pd.read_parquet(DEST/"ledger.parquet")
    summary=[];cells=[]
    for group,g in f.groupby(["period","scale","bank","policy_stop","plan"]):
        tags=dict(zip(["period","scale","bank","policy_stop","plan"],group))
        p=g.dropna(subset=["returns","pnl"]).copy()
        win=p.pnl>0;hit=p.returns==1
        for (reached,positive),q in p.groupby([hit,win]):
            cells.append(dict(**tags,physical=reached,after_cost_positive=positive,n=len(q),cash=q.pnl.sum(),
                              median=q.pnl.median(),first_contact=q.outcome.eq(1).sum(),at_stop=q.outcome.eq(2).sum(),
                              by_clock=q.outcome.eq(0).sum(),mae_p90=q.mae.quantile(.9)))
        summary.append(dict(**tags,placed=len(g),joint_known=len(p),missed_comparison=len(g)-len(p),
                            eventual_return=hit.sum(),cash_positive=win.sum(),return_positive=(hit&win).sum(),
                            return_zero_or_loss=(hit&~win).sum(),no_return_still_positive=(~hit&win).sum(),
                            no_return_zero_or_loss=(~hit&~win).sum(),label_disagreement=(win!=hit).mean(),
                            non_return_profit=p.loc[~hit&win,"pnl"].sum(),return_nonpositive_cash=p.loc[hit&~win,"pnl"].sum()))
    pd.DataFrame(cells).to_csv(DEST/"success_cells.csv",index=False)
    pd.DataFrame(summary).to_csv(DEST/"success_disagreement.csv",index=False)


if __name__=="__main__":run()
