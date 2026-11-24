"""Reassign the exact same rule mix within date and observable availability of wall families."""
import numpy as np
import pandas as pd
from .engine import OUT


def run():
    frame=pd.read_parquet(OUT/"choose_walls.parquet").reset_index()
    rng=np.random.default_rng(5601)
    all_arms=[k for k in frame if k.startswith(("adjacent_","band300_","band900_")) and not k.endswith("_choice")]
    frame["WAIT"]=0.
    names=["WAIT",*all_arms]
    rows=[]
    for population,part in [("aug",frame[frame.date>="2026-08-27"]),("feb",frame[frame.date<"2026-03"])]:
        d=part[part[all_arms].notna().all(axis=1)].reset_index(drop=True)
        cash=d[names].to_numpy()
        ix=np.arange(len(d))
        for policy in ("conditional","conditional_positive","static_prior"):
            orig=d[policy+"_choice"].map({v:k for k,v in enumerate(names)}).to_numpy()
            groups=list(d.groupby(["date","ok_adjacent","ok_band300","ok_band900"]).indices.values())
            vals=[]
            for _ in range(1500):
                new=orig.copy()
                for group in groups:
                    new[group]=rng.permutation(orig[group])
                vals.append(cash[ix,new].sum())
            actual=cash[ix,orig].sum()
            rows.append(dict(cohort=population,policy=policy,n=len(d),net=actual,shuffled_mean=np.mean(vals),
                        low=np.quantile(vals,.025),high=np.quantile(vals,.975),actual_minus_mean=actual-np.mean(vals)))
    pd.DataFrame(rows).to_csv(OUT/"matched_rule_shuffle.csv",index=False)

if __name__=="__main__": run()
