"""Independently locate the first executable trigger for each sealed parent order."""
import json
import numpy as np
import pandas as pd

from experiments.poi_exit_reentry.replay import LATENCY_NS, load_native
from experiments.poi_route_risk.prepare import NS
from .parent import MAP, OUT


def audit_day(day, orders):
    quotes = load_native(MAP/day/"quotes.parquet",int(orders.decision_ns.min()-16*NS),
                         int(orders.decision_ns.max()+3603*NS))
    audit = []
    for r in orders.itertuples():
        at = int(quotes.t.searchsorted(r.decision_ns,"right")-1)
        end = int(quotes.ends[quotes.ends.searchsorted(at,side="right")])
        start = int(quotes.t.searchsorted(r.decision_ns+LATENCY_NS))
        if at<0 or start>=end or quotes.t[start]-r.decision_ns>NS:
            if r.exit_kind!="unknown" or r.entry_ns!=-1:
                raise AssertionError("Unsupported entry with reported execution")
            audit.append(dict(origin_id=r.origin_id,exit_kind="unknown",pnl=None))
            continue
        paid,mark,entry_size,exit_size = ((quotes.ask,quotes.bid,quotes.ask_size,quotes.bid_size)
                                         if r.side==1 else
                                         (quotes.bid,quotes.ask,quotes.bid_size,quotes.ask_size))
        assert r.entry_ns==quotes.t[start] and round(r.entry_px*NS)==paid[start]
        deadline = quotes.t[start]+3600*NS
        timer = int(quotes.t.searchsorted(deadline))
        tail = mark[start:min(timer,end)]
        risk_stop = r.stop if r.width==1 else r.wide_stop
        hits_take = (tail-round(r.take*NS))*r.side>=0
        hits_stop = (tail-round(risk_stop*NS))*r.side<=0
        first_hits = np.flatnonzero(hits_take|hits_stop)
        trigger = deadline
        kind = "timer"
        if len(first_hits) and quotes.t[start+first_hits[0]]+LATENCY_NS<deadline:
            k = first_hits[0]
            trigger = quotes.t[start+k]
            kind = "stop" if hits_stop[k] else "target"
        due = trigger if kind=="timer" else trigger+LATENCY_NS
        exit_i = int(quotes.t.searchsorted(due))
        if exit_i>=end or quotes.t[exit_i]-trigger>NS:
            if r.exit_kind!="unknown":
                raise AssertionError("Unsupported liquidation with reported execution")
            audit.append(dict(origin_id=r.origin_id,exit_kind="unknown",pnl=None))
            continue
        pnl = r.side*int(mark[exit_i]-paid[start])/NS
        assert (r.exit_kind==kind and r.exit_ns==quotes.t[exit_i]
                and round(r.exit_px*NS)==mark[exit_i] and abs(pnl-r.parent_cash)<1e-8)
        assert entry_size[start]>=1 and exit_size[exit_i]>=1
        audit.append(dict(origin_id=r.origin_id,exit_kind=kind,pnl=pnl,
                          entry_wait_ms=(r.entry_ns-r.decision_ns)/1e6,
                          exit_wait_ms=(r.exit_ns-trigger)/1e6,
                          entry_size=int(entry_size[start]),exit_size=int(exit_size[exit_i])))
    return audit


def main():
    orders = pd.read_parquet(OUT/"parents.parquet")
    rows = [record for day,group in orders.groupby("date") for record in audit_day(day,group)]
    verified = pd.DataFrame(rows)
    verified.to_parquet(OUT/"parent_fill_checks.parquet",index=False)
    receipt = dict(orders=len(orders),independent_rows=len(verified),
                   known=int(verified.pnl.notna().sum()),unknown=int(verified.pnl.isna().sum()),
                   cash=round(verified.pnl.sum(),8),min_size_entry=int(verified.entry_size.min()),
                   min_size_exit=int(verified.exit_size.min()),additional_fee=0,
                   implementation="integer bid/ask first crossing scan independent of route_risk.trace")
    (OUT/"parent_execution_audit.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(receipt)


if __name__=="__main__":
    main()
