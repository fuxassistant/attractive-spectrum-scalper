from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .resistance import BASE, DATA, EXTRA, NS, OUT, read


def main():
    events = pd.read_parquet(OUT/"events.parquet")
    late = events.query("period=='late'").copy()
    preds = pd.read_parquet(OUT/"predictions.parquet")
    table = preds.groupby(["kind","phase","target","day","model"]).loss.mean().unstack()
    table["improvement"] = table.geometry-table["map"]
    table.to_csv(OUT/"daily_scores.csv")
    rows = []
    for (phase,kind), g in late.groupby(["phase","kind"]):
        for target in ["slow","stall","bounce","follow"]:
            x = g[g.slow.notna()].copy() if target=="slow" else g[g.label.ne("unknown")].copy()
            x["y"] = x.slow if target=="slow" else x.label.eq(target)
            perday = x.groupby(["day","hot"]).y.mean().unstack()
            diff = (perday[True]-perday[False]).to_numpy()
            # All equally weighted day-block bootstrap samples; only four independent dates.
            draws = np.array(list(product(diff, repeat=len(diff)))).mean(axis=1)
            rows.append(dict(phase=phase,kind=kind,target=target,days=len(diff),
                             positive_days=int((diff>0).sum()),mean_day_difference=diff.mean(),
                             lo=np.quantile(draws,.025),hi=np.quantile(draws,.975),
                             daily="/".join(f"{v:+.3f}" for v in diff)))
    pd.DataFrame(rows).to_csv(OUT/"contrasts.csv",index=False)
    bins = []
    for target in ["resolved","slow"]:
        x=events.query("phase=='contact' and kind=='poi'").copy()
        x=x[x.slow.notna()] if target=="slow" else x[x.label.ne("unknown")]
        x["y"]=x.slow if target=="slow" else x.resolved.astype(float)
        fit=x.period.eq("early")
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=500))
        model.fit(x.loc[fit,BASE+EXTRA],x.loc[fit,"y"])
        p=model.predict_proba(x[BASE+EXTRA])[:,1]
        limits=np.quantile(p[fit],[1/3,2/3])
        x["bin"]=np.searchsorted(limits,p)
        x["p"]=p
        bins.append(x[x.period.eq("late")].groupby("bin").agg(
            n=("y","size"),actual=("y","mean"),forecast=("p","mean")).reset_index().assign(target=target))
    pd.concat(bins).to_csv(OUT/"rank_bins.csv",index=False)
    folder=DATA/"2026-09-23"
    b=read(folder,"bricks")
    lower=pd.Timestamp("2026-09-23 13:30Z").value
    upper=lower+1800*NS
    runs=[]
    for sc,g in b.groupby("sc"):
        g=g.sort_values("t").reset_index(drop=True)
        for _,run in g.groupby(g.di.ne(g.di.shift()).cumsum()):
            a,bx=run.index[[0,-1]]
            if a<1 or bx+1>=len(g) or g.t.iat[a]<lower or g.t.iat[bx+1]>=upper or g.di.iat[a]!=1:
                continue
            if g.seg.iat[a-1]!=g.seg.iat[bx+1]:
                continue
            runs.append(dict(scale=sc,first_ns=g.t.iat[a],confirmed_end_ns=g.t.iat[bx+1],
                             chart_rise=round(g.px.iat[bx]-g.px.iat[a-1],2),bodies=int(run.batch.sum())))
    pd.DataFrame(runs).to_csv(OUT/"chart_bounces.csv",index=False)


if __name__=="__main__":
    main()
