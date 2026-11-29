"""Exact spread decomposition at the actual two fills of each one-unit completed trade."""
import pandas as pd
import numpy as np

from .inputs import NS, MS100, OUT, book


def main():
    parts=[]
    for name,dest in [("trend",OUT),("range",OUT/"range")]:
        x=pd.read_parquet(dest/"ledger.parquet")
        x=x[x.policy.isin(["tight60","tight","tiny","small","floor","trail","large","reach_only"]) & x.cash.notna()]
        parts.append(x.assign(bank=name))
    rows=[]
    for day,g in pd.concat(parts,ignore_index=True).groupby("day"):
        q=book(day)
        t,b,a=(q[c].to_numpy() for c in ["available_ns","bid_nano","ask_nano"])
        en=t.searchsorted(g.signal_ns+MS100,"right")-1
        ex=t.searchsorted(g.end,"right")-1
        cash=g.cash.to_numpy()
        charge=((a[en]-b[en])+(a[ex]-b[ex]))/(2*NS)
        gross=g.side.to_numpy()*((a[ex]+b[ex])-(a[en]+b[en]))/(2*NS)
        np.testing.assert_allclose(gross-charge,cash,atol=1.e-8,rtol=0)
        rows.append(g[["period","bank","policy","id","day","signal_ns"]].assign(
            cash=cash,midpoint_change=gross,spread_cost=charge,entry_spread=(a[en]-b[en])/NS))
    joined=pd.concat(rows,ignore_index=True)
    joined.groupby(["bank","period","policy"]).agg(n=("cash","size"),cash=("cash","sum"),
             midpoint_change=("midpoint_change","sum"),spread_cost=("spread_cost","sum"),
             per_trade_cost=("spread_cost","mean"),median_entry_spread=("entry_spread","median")
             ).to_csv(OUT/"cost_decomposition.csv")


if __name__=="__main__":
    main()
