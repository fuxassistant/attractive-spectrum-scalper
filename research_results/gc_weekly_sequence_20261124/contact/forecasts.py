"""What model forecasts buy at first passage, with fixed single-position clocks."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from fit import reserve,summarize,NS

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
import evaluate


def queue():
    z=pd.read_parquet(RUN/"evaluation/ledger.parquet").merge(pd.read_parquet(HERE/"actions.parquet"),
                on="origin_id",validate="one_to_one")
    both=z.exit_ns.ge(0)&z.aligned_exit_ns.ge(0)
    z["release"]=np.where(both,np.maximum(z.exit_ns,z.aligned_exit_ns),z.signal_ns+901*NS)
    z=z.sort_values(["signal_ns","priority","origin_id"])
    keep=reserve(z,"signal_ns","release",901*NS)
    return z[z.origin_id.isin(keep)].copy()


def initial_bounds(z):
    out=[]
    for group,cond in [("all",np.ones(len(z),bool)),("spread_quarter",z.x_spread.le(.25*z.scale)),
                       ("retrospective_hits_only",z.y_follow.notna())]:
        q=z[cond & z.aligned_follow.notna() & z.follow.notna()]
        for name,f,i in [("mechanical",q.follow,q.opp),("aligned",q.aligned_follow,q.aligned_invert)]:
            move=(f-i)/2
            spread=-(f+i)/2
            hit=q.y_follow.notna()
            oracle=np.where(q.loc[hit,"y_follow"]>0,f[hit],i[hit])
            out.append(dict(group=group,exit=name,slots=len(q),mean_abs_move=move.abs().mean(),
                mean_cost=spread.mean(),required_size_weighted_correct=.5*(1+spread.sum()/move.abs().sum()),
                known_first=len(oracle),fraction_profitable_oracle_on_hits=np.mean(oracle>0),
                average_oracle_on_hits=oracle.mean()))
    pd.DataFrame(out).to_csv(HERE/"economic_threshold.csv",index=False)


def from_predictions():
    both=queue()
    initial_bounds(both)
    post=pd.read_parquet(HERE/"weekly.parquet")
    accounts=[]; aligned=[]
    for family,base in [("lstm","base"),("mamba","mamba_core")]:
        p=pd.read_parquet(RUN/family/"predictions.parquet",columns=["variant","origin_id","p_follow","p_reach","p_break"])
        p=p[p.variant.eq(base)].drop(columns="variant")
        assert len(p)==44200
        later=post.merge(p,on="origin_id",validate="one_to_one")
        prob=np.where(later.touch_side==later.side,later.p_follow,1-later.p_follow)
        for name,action in [("agree",np.where(prob>=.5,1,-1)),
                            ("confident",np.select([prob>=.55,prob<=.45],[1,-1],0)),
                            ("active_breakout",np.where(later.p_reach>=.90,1,0)),
                            ("active_fade",np.where(later.p_reach>=.90,-1,0))]:
            for clock in ["fixed","open"]:
                accounts+=summarize(later,action,family+"_"+name,clock)
        z=both.merge(p,on="origin_id",validate="one_to_one")
        # Fixed schedule reserving the longer of the two causal trade durations.
        output=[("forced",np.where(z.p_follow>=.5,1,-1)),
                ("conf55",np.select([z.p_follow>=.55,z.p_follow<=.45],[1,-1],0))]
        for plan,action in output:
            engaged=action!=0
            ok=z.aligned_follow.notna()&z.follow.notna()
            for clock,f,i in [("aligned",z.aligned_follow,z.aligned_invert),("mechanical",z.follow,z.opp)]:
                vals=np.where(action==1,f,np.where(action==-1,i,0))
                observed=z.loc[ok,["week"]].assign(cash=vals[ok])
                weekly=observed.groupby("week").cash.sum()
                lo,hi=evaluate.ci(weekly)
                aligned.append(dict(family=family,plan=plan,clock=clock,slots=len(z),known=ok.sum(),
                    known_active=np.sum(ok&engaged),dollars=weekly.sum(),positive_weeks=weekly.gt(0).sum(),
                    lo=lo,hi=hi,without_best=weekly.sum()-weekly.max()))
    pd.DataFrame(accounts).to_csv(HERE/"after_model.csv",index=False)
    pd.DataFrame(aligned).to_csv(HERE/"aligned_model.csv",index=False)


if __name__=="__main__":
    if "--bounds" in sys.argv:initial_bounds(queue())
    else:from_predictions()
