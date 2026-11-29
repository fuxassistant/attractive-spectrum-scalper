"""Independent BBO/barrier and account comparison for the 90-minute policy receipts."""
import json

import numpy as np
import pandas as pd

from experiments.poi_exit_reentry.audit import read_book
from experiments.poi_route_risk.prepare import NS, catalog, clock
from .economics import OUT


def first_index(mask):
    where = np.flatnonzero(mask)
    return where[0] if len(where) else len(mask)


def bracket_result(t, prices, start, end, anchor, side, risk, deadline):
    last = min(t.searchsorted(deadline),end)
    net = (prices[start:last]-anchor)*side
    # Independent calculation checks each boundary separately on the native path.
    gain = first_index(net>=4*risk-1e-8)
    loss = first_index(net<=-risk+1e-8)
    at = min(gain,loss)
    if at<len(net) and t[start+at]+100_000_000<deadline:
        trigger = int(t[start+at])
        kind = "target" if gain<loss else "stop"
        earliest = trigger+100_000_000
    else:
        trigger = earliest = int(deadline)
        kind = "timer"
    i = int(t.searchsorted(earliest))
    if i>=end or t[i]-trigger>NS:
        return trigger,-1,"unknown"
    return trigger,i,kind


def equal(factual, report):
    np.testing.assert_allclose(factual,report,rtol=0,atol=1e-7,equal_nan=True)


def audit():
    files = ("econ_paths","econ_confirmed_paths","econ_visit_paths")
    data = pd.concat([pd.read_parquet(OUT/(name+".parquet")) for name in files],ignore_index=True)
    sources = {r["date"]:r for r in catalog()}
    native_fills = counter_fills = fallbacks = 0
    for day,g in data.groupby("date"):
        bell = clock(day,"17:00","America/New_York")
        top = min(bell-1,int(g.tp_ns.max()+5401*NS))
        t,b,a,bs,az,valid,cuts = read_book(sources[day]["key"],int(g.tp_ns.min()),top)
        for _,r in g.groupby("origin_id"):
            first = r.iloc[0]
            i = t.searchsorted(first.tp_ns)
            assert t[i]==first.tp_ns and valid[i] and min(bs[i],az[i])>=1
            limit = cuts[cuts.searchsorted(i,side="right")]
            bad_size = first_index((bs[i:limit]<1)|(az[i:limit]<1))
            end = i+bad_size
            mark,contra,qty = (b,a,bs) if first.side==1 else (a,b,az)
            equal(mark[i],first.tp_px)
            due = int(first.tp_ns+5400*NS)
            trig,k,reason = bracket_result(t,mark,i,end,mark[i],first.side,first.risk,due)
            gain = (mark[k]-mark[i])*first.side if k>=0 else np.nan
            for x in r.itertuples():
                assert trig==x.cap_trigger_ns and reason==x.cap_kind and x.cap_exec_ns==(t[k] if k>=0 else -1)
                equal(gain,x.hold_inc)
                live = x.checkpoint_ns<trig and x.checkpoint_ns<=t[end-1] and x.checkpoint_ns<due
                assert x.protected_live==live
                j = int(t.searchsorted(x.checkpoint_ns+100_000_000))
                filled = live and j<end and t[j]-x.checkpoint_ns<=NS
                assert x.decision_fill_ns==(t[j] if filled else -1)
                if not filled:
                    equal([x.close_inc,x.reverse_inc],[np.nan,np.nan])
                    continue
                native_fills+=1
                close = (mark[j]-mark[i])*first.side
                equal([close,mark[j],qty[j]],[x.close_inc,x.decision_price,x.reversal_size])
                assert x.reverse_open==(qty[j]>=2)
                if qty[j]==1:
                    fallbacks+=1
                    equal(close,x.reverse_inc)
                    assert x.reverse_exit_ns==t[j] and x.reverse_kind=="one_lot_close"
                    continue
                counter_fills+=1
                _,exit_i,kind = bracket_result(t,contra,j,end,mark[j],-first.side,first.risk,due)
                fresh = (contra[exit_i]-mark[j])*(-first.side) if exit_i>=0 else np.nan
                equal([fresh,close+fresh],[x.fresh_pnl,x.reverse_inc])
                assert x.reverse_exit_ns==(t[exit_i] if exit_i>=0 else -1) and x.reverse_kind==kind
    receipt = dict(origins=int(data.origin_id.nunique()),date_count=int(data.date.nunique()),case_rows=len(data),
                   checkpoint_fills=native_fills,opposite_unit_available=counter_fills,one_lot_fallback=fallbacks,
                   checks="Native clocks, spread sides, six order states, depth, separate stop/take first hits and protected terminal cash")
    (OUT/"econ_audit.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(receipt)


if __name__=="__main__":
    audit()
