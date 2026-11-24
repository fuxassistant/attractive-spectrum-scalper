"""Separate quote-reference spread, market movement and explicit fees on common observed slots."""
import pandas as pd
from .engine import OUT,FEE


def run():
    a=pd.read_parquet(OUT/"anchors.parquet")
    s=pd.read_parquet(OUT/"outcomes.parquet")
    t=pd.read_parquet(OUT/"trades.parquet")
    keys=["date","anchor_ns"]
    support=s.groupby(keys).unknown.max().rename("any_unknown").reset_index()
    base=s.merge(a[keys+["eligible","pair"]],on=keys).merge(support,on=keys)
    base=base[base.eligible & base.any_unknown.eq(0)].copy()
    base["spread_drag"]=base.net_mid_gross-base.gross
    base["commission"]=FEE*base.n
    parts=[]
    for label,rows in [("early",base[base.date<"2026-08-27"]),("test",base[base.date>="2026-08-27"])]:
        for by in (["rule"],["rule","pair"]):
            z=rows.groupby(by).agg(slots=("anchor_ns","size"),legs=("n","sum"),mid_move=("net_mid_gross","sum"),
                spread_drag=("spread_drag","sum"),after_spread=("gross","sum"),commissions=("commission","sum"),net=("net","sum")).reset_index()
            if "pair" not in z: z["pair"]="ALL"
            parts.append(z.assign(period=label))
    res=pd.concat(parts,ignore_index=True)
    res.to_csv(OUT/"common_costs.csv",index=False)
    # Reconstruct bid/ask + fee arithmetic and same-quote, opposite-direction flips.
    assert ((t.side*(t.exit_price-t.entry_price)-t.gross).abs()<1e-8).all()
    assert ((t.gross-FEE-t.net).abs()<1e-8).all()
    flip=t[t.rule=="turn22"].sort_values(["anchor_ns","leg"])
    prev=flip.groupby("anchor_ns").shift()
    m=flip.leg>1
    assert flip[m].entry_fill.eq(prev[m].exit_fill).all() and flip[m].entry_price.eq(prev[m].exit_price).all()
    assert flip[m].side.eq(-prev[m].side).all()
    print(res.query("period=='test' and pair=='ALL'").to_string(index=False))

if __name__=="__main__":
    run()
