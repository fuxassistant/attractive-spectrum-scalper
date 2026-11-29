"""Event-paired, week-clustered visit and directional-cash comparisons."""
import numpy as np
import pandas as pd

from .dataset import OUT
from .mirror_eval import regimes


def clustered(series,week):
    h=pd.DataFrame(dict(v=series,w=week)).dropna()
    sums=h.groupby("w").v.agg(["sum","size"])
    n=len(sums)
    if not n:return {"n":0,"weeks":0,"mean":np.nan}
    row=dict(n=len(h),weeks=n,mean=h.v.mean(),median_week_mean=(sums["sum"]/sums["size"]).median())
    if n>=6:
        rng=np.random.default_rng(123461)
        take=rng.integers(0,n,(4000,n))
        estimate=sums["sum"].to_numpy()[take].sum(1)/sums["size"].to_numpy()[take].sum(1)
        row.update(lo=np.quantile(estimate,.025),hi=np.quantile(estimate,.975))
    return row


def run():
    f=pd.read_parquet(OUT/"mirror_paths.parquet").merge(pd.read_parquet(OUT/"mirror_first.parquet"),on="id",validate="one_to_one")
    f["week"]=pd.to_datetime(f.day).dt.to_period("W-SUN")
    rows=[]
    for split,g in f.groupby("split"):
        cells=regimes(g);cells["all"]=np.ones(len(g),bool)
        for name,keep in cells.items():
            p=g[keep]
            both=p.kind_inf.ge(0)&p.away_kind_inf.ge(0)
            hit=p.kind_inf.eq(1).astype(float);away=p.away_kind_inf.eq(1).astype(float)
            direction=p.physical_first.isin(["toward","away"])
            series={"toward_minus_away_visit":(hit-away).where(both),
                    "toward_first_rate":p.physical_first.eq("toward").astype(float).where(direction),
                    "toward_minus_away_cap4":p.pnl4-p.away_pnl4,
                    "toward_minus_away_cap8":p.pnl8-p.away_pnl8}
            for target,x in series.items(): rows.append(dict(split=split,cell=name,target=target,**clustered(x,p.week)))
    pd.DataFrame(rows).to_csv(OUT/"mirror_paired_intervals.csv",index=False)


if __name__=="__main__":run()
