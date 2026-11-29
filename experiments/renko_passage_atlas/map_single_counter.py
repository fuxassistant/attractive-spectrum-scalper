"""Trace a resumed direction back through its completed one-body counter-run."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_results/renko_passage_atlas"
OLD = ROOT / "research_results/gc_session_trend_20261124/data/opportunities.parquet"
KEYS = ["date","symbol","segment_start","scale"]


def main():
    origins = pd.read_parquet(OLD, columns=[*KEYS,"signal_ns","origin_id","side","fixed_slot"])
    origins = origins[origins.fixed_slot].copy()
    events = pd.read_parquet(OUT/"map_events.parquet")
    banks = dict(tuple(events.groupby(KEYS,sort=False)))
    records = []
    for key, block in origins.groupby(KEYS,sort=False):
        history = banks[key].sort_values("available_ns").reset_index(drop=True)
        idx = history.available_ns.to_numpy().searchsorted(block.signal_ns.to_numpy(), "right")-1
        assert (idx>=0).all()
        current = history.iloc[idx]
        np.testing.assert_array_equal(current.direction,block.side)
        for row,j in zip(block.itertuples(),idx):
            turn = history.iloc[j]
            if turn.prior_bricks != 1:
                continue
            record = dict(origin_id=row.origin_id,date=row.date,scale=row.scale,
                          signal_ns=row.signal_ns,resumed_side=int(row.side),
                          resumed_at_ns=int(turn.available_ns),counter_net=turn.prior_net,
                          counter_seconds=turn.prior_seconds,earlier_confirmations=j)
            if j:
                prior = history.iloc[j-1]
                assert prior.direction==-row.side and prior.available_ns < turn.available_ns <= row.signal_ns
                record.update(counter_at_ns=int(prior.available_ns),trend_bodies=int(prior.prior_bricks),
                              trend_net=prior.prior_net,trend_seconds=prior.prior_seconds,
                              trend_efficiency=prior.prior_efficiency,
                              trend_until_last_print=prior.net_before_last_print)
            # On the second turn in a segment, the preceding trend began at the
            # session grid anchor and its own directional beginning is unobserved.
            record["coverage"] = "no_earlier_turn" if j==0 else "anchor_limited" if j==1 else "full"
            records.append(record)
    frame = pd.DataFrame(records)
    frame["counter_at_ns"]=pd.array([rec.get("counter_at_ns") for rec in records],dtype="Int64")
    frame.to_parquet(OUT/"map_single_counter.parquet",index=False)
    history = pd.read_parquet(OUT/"paths.parquet",columns=["origin_id","entry_ns","race8_15","long_hit8_ns","short_hit8_ns"])
    test = frame[frame.date.ge("2025-11-03")].merge(history,on="origin_id",validate="one_to_one")
    coverage = test.coverage.value_counts().to_dict()
    data = test[test.coverage.eq("full")].copy()
    data["group"]=pd.cut(data.trend_bodies,[0,1,3,np.inf],labels=["one","two_three","four_plus"])
    output=[]
    for label,g in [("all",data),*data.groupby("group",observed=True)]:
        known=g.race8_15.ne("UNKNOWN")
        hits=g[g.race8_15.isin(["LONG","SHORT"])]
        winning_side=np.where(hits.race8_15.eq("LONG"),1,-1)
        first=np.where(hits.race8_15.eq("LONG"),hits.long_hit8_ns,hits.short_hit8_ns)
        output.append(dict(group=label,origins=len(g),dates=g.date.nunique(),known=int(known.sum()),
             hits=len(hits),pct_either=100*len(hits)/known.sum(),
             pct_resume_won=100*(winning_side==hits.resumed_side).mean(),
             median_seconds_first=np.median((first-hits.entry_ns)/1e9),
             median_trend_net=g.trend_net.median(),median_trend_seconds=g.trend_seconds.median()))
    stats=pd.DataFrame(output)
    stats.to_csv(OUT/"map_single_counter.csv",index=False)
    print(coverage)
    print(stats.round(2).to_string(index=False))


if __name__=="__main__":
    main()
