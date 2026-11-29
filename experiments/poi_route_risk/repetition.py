"""Yesterday's matured opening result on two matching contests of the same edge."""
import numpy as np
import pandas as pd

from .learn import interval
from .prepare import OUT


def opening_pairs(o):
    prev = o[["date","symbol","venue","side","outcome","mature_ns"]].rename(columns={
        "date":"prior_date","side":"prior_side","outcome":"prior_outcome","mature_ns":"prior_maturity"})
    pairs = o.merge(prev,on=["prior_date","symbol","venue"],validate="many_to_one",how="left")
    pairs["same"] = (pairs.side!=0)&(pairs.side==pairs.prior_side)
    known = ["expand","reject"]
    pairs["decidable"] = pairs.outcome.isin(known)&pairs.prior_outcome.isin(known)&(pairs.prior_maturity<pairs.decision_ns)
    return pairs


def main():
    o = pd.read_parquet(OUT/"opening.parquet")
    pairs = opening_pairs(o)
    pairs.to_parquet(OUT/"opening_pairs.parquet",index=False)
    known = pairs[pairs.same & pairs.decidable].copy()
    train = o[(o.date<"2026-04-01") & o.outcome.isin(["expand","reject"])].copy()
    base = train.assign(y=train.outcome=="expand").groupby(["venue","side"]).y.mean()
    known["majority"] = [int(base.loc[v,s]>=.5) for v,s in zip(known.venue,known.side)]
    known["month"] = known.date.str[:7]
    tests,table = [],[]
    for period,part in (("all_descriptive",known),("test",known[known.date>="2026-06-01"])):
        for group,sub in (("both",part),("upper",part[part.side==1]),("lower",part[part.side==-1]),
                          ("London",part[part.venue=="London"]),("NewYork",part[part.venue=="NewYork"]),
                          ("aligned",part[part.aligned==1]),("countertrend",part[part.aligned==0])):
            sub = sub.reset_index(drop=True)
            if not len(sub):
                continue
            truth = sub.outcome.to_numpy()=="expand"
            yesterday = sub.prior_outcome.to_numpy()=="expand"
            wins = truth!=yesterday
            majority_right = truth==sub.majority.to_numpy()
            weeks = pd.to_datetime(sub.date).dt.to_period("W").astype(str)
            lo,hi = interval(wins.astype(float),weeks)
            groups = sub.groupby(["month","venue","side"],sort=False).indices
            rng = np.random.default_rng(215)
            null = []
            for _ in range(2000):
                shuffled = yesterday.copy()
                for ids in groups.values():
                    shuffled[ids] = rng.permutation(yesterday[ids])
                null.append(np.mean(truth!=shuffled))
            pvalue = (1+np.count_nonzero(np.array(null)>=wins.mean()-1e-12))/(len(null)+1)
            tests.append(dict(period=period,group=group,n=len(sub),opposite=wins.sum(),repeat=(~wins).sum(),
                              accuracy=wins.mean(),ci_lo=lo,ci_hi=hi,majority_accuracy=majority_right.mean(),
                              trend_accuracy=(truth==sub.aligned.to_numpy()).mean(),shuffle_mean=np.mean(null),
                              shuffle_upper_tail=pvalue,weeks=weeks.nunique()))
            for previous,g in sub.groupby("prior_outcome"):
                table.append(dict(period=period,group=group,previous=previous,n=len(g),
                                  expand=(g.outcome=="expand").sum(),reject=(g.outcome=="reject").sum()))
    pd.DataFrame(tests).to_csv(OUT/"opening_rules.csv",index=False)
    pd.DataFrame(table).to_csv(OUT/"opening_table.csv",index=False)
    pairs.groupby(["venue","outcome"]).size().rename("n").to_csv(OUT/"opening_coverage.csv")


if __name__=="__main__":
    main()
