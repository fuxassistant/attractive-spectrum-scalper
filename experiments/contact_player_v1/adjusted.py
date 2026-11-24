"""Separate the effect of an entry veto from modifying the take-profit price on accepted orders."""
import pandas as pd
import numpy as np
from .tape import OUT

def run():
    base=pd.read_parquet(OUT/"policy_book.parquet").query("policy=='rich_active'").copy()
    arms=pd.read_parquet(OUT/"target_room.parquet")
    rows=[]
    for ratio in (0.,.5,1.):
        g=base.merge(arms[arms.ratio.eq(ratio)].rename(columns={"gate":"action","net":"adjusted"}),
                     on=["anchor_ns","date","action"],how="left",validate="m:1")
        cash=g.cash.where(~g.order,g.adjusted)
        keep=g.order & g.sent.eq(True)
        for period,mask in [("aug",g.date.isin(["2026-08-27","2026-08-28"])),("fresh",g.date>"2026-08-28"),("feb",g.date<"2026-03")]:
            k=mask & cash.notna() & g.cash.notna()
            rows.append(dict(period=period,ratio=ratio,contacts=mask.sum(),selected_orders=(mask&g.order).sum(),
                 sent=(mask&keep).sum(),unknown=cash[mask].isna().sum(),net=cash[mask].sum(),
                 same_known=k.sum(),delta=(cash[k]-g.cash[k]).sum(),
                 veto_delta=-g.cash[k&g.order&~keep].sum(),target_delta=(cash[k&keep]-g.cash[k&keep]).sum()))
    pd.DataFrame(rows).to_csv(OUT/"adjusted_player.csv",index=False)
if __name__=="__main__":run()
