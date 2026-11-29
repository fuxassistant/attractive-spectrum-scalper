"""Per-fill receipt and price-direction concentration for the predeclared 0.55 race rule."""
from pathlib import Path
import numpy as np
import pandas as pd
from release import queue

HERE=Path(__file__).resolve().parent;RUN=HERE.parent


def summary(z):
    g=z.dropna(subset=["net"])
    sufficient=g.cash_move.abs().sum();friction=g.cost.sum()
    return dict(submitted=len(z),known=len(g),unknown=len(z)-len(g),net=g.net.sum(),
                mean=g.net.mean(),median=g.net.median(),gross_mid=g.cash_move.sum(),
                spread_cost=friction,absolute_mid=sufficient,weighted_price_direction=
                .5*(1+g.cash_move.sum()/sufficient) if sufficient else np.nan,
                breakeven_weighted_direction=.5*(1+friction/sufficient) if sufficient else np.nan,
                win_rate=g.net.gt(0).mean(),long=int(g.absolute_side.eq(1).sum()),
                inversion=int(g.action.eq(-1).sum()),mean_seconds=g.seconds.mean())


def main():
    l=pd.read_parquet(RUN/"evaluation/ledger.parquet").sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    p=pd.read_parquet(RUN/"race/predictions.parquet")
    p=p[p.variant.eq("race_tree")].set_index("origin_id").loc[l.origin_id].p_follow.to_numpy()
    a=np.select([p>=.55,p<=.45],[1,-1],default=0).astype(np.int8)
    chosen=queue(l.signal_ns.to_numpy(),l.exit_ns.to_numpy(),a)
    g=l[chosen].copy()
    epoch=pd.read_parquet(RUN/"data/meta.parquet",columns=["origin_id","epoch"]).set_index("origin_id").epoch
    g["epoch"]=epoch.loc[g.origin_id].to_numpy()
    g["p_follow"]=p[chosen];g["action"]=a[chosen];g["absolute_side"]=g.side*g.action
    g["net"]=np.where(g.action.eq(1),g.follow,g.opp)
    g["cash_move"]=g.absolute_side*(g.long-g.short)/2;g["cost"]=-(g.long+g.short)/2
    np.testing.assert_allclose(g.cash_move-g.cost,g.net,atol=1e-9,equal_nan=True)
    release=np.where(g.exit_ns.ge(0),g.exit_ns,g.signal_ns+901_000_000_000)
    assert np.all(g.signal_ns.to_numpy()[1:]>=release[:-1])
    g["seconds"]=(g.exit_ns-g.entry_ns).where(g.exit_ns.ge(0))/1e9
    g["period"]=pd.cut(pd.to_datetime(g.week),bins=pd.to_datetime(["2025-11-02","2026-01-04","2026-03-29","2026-06-28","2026-09-06"]),
                     labels=["NovDec","JanMar","AprJun","JulAug"],ordered=True)
    rec=[dict(key="all",value="all",**summary(g))]
    for group in ["base","session_bucket","period","action","absolute_side"]:
        rec.extend(dict(key=group,value=str(k),**summary(s)) for k,s in g.groupby(group,observed=True))
    g[["origin_id","date","symbol","epoch","signal_ns","entry_ns","exit_ns","base","priority","session_bucket","side",
      "p_follow","action","absolute_side","follow","opp","long","short","net","cash_move","cost","seconds"]].to_parquet(HERE/"released_fill_receipt.parquet",index=False)
    pd.DataFrame(rec).to_csv(HERE/"released_price_contribution.csv",index=False)
    print(pd.DataFrame(rec)[["key","value","known","net","gross_mid","spread_cost","weighted_price_direction","breakeven_weighted_direction"]].round(3).to_string(index=False))


if __name__=="__main__":main()
