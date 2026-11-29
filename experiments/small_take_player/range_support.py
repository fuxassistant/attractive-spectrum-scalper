"""Resolve stale full-book marks for the range take, holding the entry requests fixed."""
import json

import numpy as np
import pandas as pd

from .accounts import period
from .inputs import MS100, NS, OUT, book
from .learn import KEY, read_frames
from .verify import Reference


def main():
    dest=OUT/"range"
    pred=pd.read_parquet(dest/"decisions.parquet")
    paths=read_frames("paths",dest)
    cal=json.loads((dest/"calibration.json").read_text())
    x=pred.merge(paths.drop(columns="stage"),on=KEY,validate="one_to_one")
    x=x[x.day.ge("2026-08-01") & x.signal_ok & x.relative.eq(1)].copy()
    walls=pd.read_parquet(dest/"organizer.parquet",columns=["id","width","status"])
    x=x.merge(walls[walls.status.eq("offer")][["id","width"]],on="id",validate="one_to_one")
    for day,g in x[x.small_cash.isna()].groupby("day"):
        q=book(day)
        for r in g.itertuples():
            ref=Reference(q,None,r.signal_ns,r.side,age=15,gap=15)
            res=ref.run("small")
            if res[0]:
                x.at[r.Index,"small_cash"]=res[3]
                x.at[r.Index,"small_end"]=res[2]
    rows=[]
    rng=np.random.default_rng(22415)
    for day,g in x.groupby("day"):
        g=g.sort_values(["signal_ns","priority","id"]).reset_index(drop=True)
        groups=[np.asarray(a) for a in g.groupby([g.hour.floordiv(3),g.scale,g.family3]).groups.values()]
        ts=g.signal_ns.to_numpy()
        ends=g.small_end.to_numpy()
        pnl=g.small_cash.to_numpy()
        take=g.p_either.gt(cal["reach_cutoff"]).to_numpy()
        for rep in range(-3,2000):
            if rep==-3:
                select=g.width.between(3,4).to_numpy()
            elif rep==-2:
                select=np.ones(len(take),bool)
            elif rep==-1:
                select=take
            elif rep<1000:
                select=take.copy()
                for ids in groups:
                    if len(ids)>1:
                        select[ids]=take[rng.permutation(ids)]
            else:
                select=take[rng.permutation(len(take))]
            ledger=[]
            free=-1
            for i in np.flatnonzero(select):
                if ts[i]>=free:
                    ledger.append(pnl[i])
                    free=ends[i] if ends[i]>=0 else ts[i]+300*NS+2*MS100
            rows.append(dict(day=day,period=period(day),rep=rep,n=len(ledger),
                             known=np.isfinite(ledger).sum(),net=np.nansum(ledger)))
    result=pd.DataFrame(rows)
    result.to_parquet(dest/"fresh15_random_daily.parquet",index=False)
    totals=result.groupby(["period","rep"])[["n","known","net"]].sum().reset_index()
    summary=[]
    for tier,g in totals.groupby("period"):
        full=g[g.rep==-2].iloc[0]
        selected=g[g.rep==-1].iloc[0]
        example_width=g[g.rep==-3].iloc[0]
        draws=g[g.rep.between(0,999)]
        day_only=g[g.rep>=1000]
        summary.append(dict(period=tier,all=full.net,all_n=full.n,unknown_all=full.n-full.known,
                            selected=selected.net,n=selected.n,unknown=selected.n-selected.known,
                            random=draws.net.mean(),lo=draws.net.quantile(.025),hi=draws.net.quantile(.975),
                            random_ge=draws.net.ge(selected.net-1e-8).mean(),random_unknown=(draws.n-draws.known).mean(),
                            day_only_mean=day_only.net.mean(),day_only_ge=day_only.net.ge(selected.net-1e-8).mean(),
                            width3_4_n=example_width.n,width3_4_cash=example_width.net,
                            width3_4_unknown=example_width.n-example_width.known))
    pd.DataFrame(summary).to_csv(dest/"fresh15.csv",index=False)


if __name__=="__main__":
    main()
