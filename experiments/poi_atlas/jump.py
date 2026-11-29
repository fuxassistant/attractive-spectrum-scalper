"""Inspect the native quote and independent trades ledger for the largest repeat residual."""
import json

import numpy as np
import pandas as pd

from experiments.poi_route_risk.prepare import CACHE, NS, ROOT, TAPE
from .trees import OUT


def main():
    cases=pd.read_json(OUT.parent/"review/market.json")
    r=cases.loc[cases["gradient"].idxmax()]
    src=next(s for s in json.loads((CACHE.parent/"sources.json").read_text()) if s["date"]==str(r.date)[:10])
    begin,end=int(r.decision_ns)-NS,int(r.action_exit_ns)+NS
    q=pd.read_parquet(ROOT/"market"/src["key"]/"quotes.parquet",filters=[
        ("available_ns",">=",begin),("available_ns","<=",end)])
    tape=pd.read_parquet(TAPE/(src["date"]+".parquet"),filters=[("ts_recv",">=",begin),("ts_recv","<=",end)])
    q=q.drop_duplicates("available_ns",keep="last")
    mark=(q.bid_nano if r.action_side==1 else q.ask_nano)/NS
    crossed=((mark-r.goal_px)*r.action_side>=-1.e-8)&(q.available_ns>=r.entry_ns+100_000_000)
    first=q.loc[crossed].iloc[0]
    exitrow=q[q.available_ns>=first.available_ns+100_000_000].iloc[0]
    assert exitrow.available_ns==r.action_exit_ns and abs(r.exit_px-exitrow.bid_nano/NS)<1.e-8
    active=q[q.available_ns.between(r.entry_ns,r.action_exit_ns)]
    assert active.valid.all() and active.epoch.nunique()==1
    witnessed=tape[tape.ts_recv.between(r.entry_ns,r.action_exit_ns)]
    receipt=dict(episode=r.episode_id,symbol=src["symbol"],date=src["date"],entry=float(r.entry_px),
        target_trigger_price=r.goal_px,entry_ns=int(r.entry_ns),first_cross_ns=int(first.available_ns),
        bid_cross=first.bid_nano/NS,exit_ns=int(exitrow.available_ns),exit_price=float(r.exit_px),
        exit_vs_cross_ms=(exitrow.available_ns-first.available_ns)/1.e6,
        bid_size_exit=int(exitrow.bid_size),distinct_publications=len(active),prints=len(witnessed),
        traded_contracts=int(witnessed["size"].sum()),min_trade=float(witnessed.price.min()),
        max_trade=float(witnessed.price.max()),max_delta_publication_ms=np.diff(active.available_ns).max()/1.e6,
        version="native quote groups and independent classified prints from the same capture")
    (OUT/"jump.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(receipt)


if __name__=="__main__":
    main()
