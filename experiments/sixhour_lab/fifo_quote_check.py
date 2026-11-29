"""Verify a reproducible sample of first-leg liquidation actions directly from uncompressed GC quotes."""
import json
import numpy as np
import pandas as pd

from experiments.small_take_player.inputs import book
from .fifo_first_fill import OUT, LAT


def run():
    requests=[]
    for clock, folder in [("now",OUT), *[(str(k)+"s",OUT/("wait_"+str(k)+"s")) for k in (3,30,120)],
                          *[(str(k)+"usd",OUT/("brick_"+str(k))) for k in (1,2)]]:
        rows=pd.read_parquet(folder/"states.parquet")
        rows=rows[rows.reason=="cancel_then_market"]
        for side in [-1,1]:
            requests.append(rows[rows.side==side].sample(n=1,random_state=260611).assign(clock=clock))
    chosen=pd.concat(requests,ignore_index=True)
    result=[]
    for date,g in chosen.groupby("day"):
        raw=book(date)
        ns=raw.available_ns.to_numpy()
        for r in g.itertuples():
            end=int(r.close_end)
            assert end==r.decision+2*LAT
            pos=ns.searchsorted(end,side="right")-1
            assert pos>=0 and raw.valid.iat[pos] and end-ns[pos]<=15e9
            actual=(raw.bid_nano.iat[pos] if r.side==1 else raw.ask_nano.iat[pos])*1e-9
            pnl=r.side*(actual-r.opening)
            assert abs(pnl-r.close_cash)<1e-7
            result.append(dict(id=r.id,day=date,clock=r.clock,side=r.side,decision_ns=r.decision,
                               close_ns=end,last_quote_ns=int(ns[pos]),paid_on_exit=actual,
                               cash_direct=pnl,cash_stored=r.close_cash))
    pd.DataFrame(result).to_csv(OUT/"quote_spotcheck.csv",index=False)
    assert len(result)==12
    (OUT/"quote_spotcheck.json").write_text(json.dumps(dict(checks=len(result),unique_days=chosen.day.nunique(),
                              direct_quote_cash_mismatches=0,seed=260611),indent=2))


if __name__=="__main__":
    run()
