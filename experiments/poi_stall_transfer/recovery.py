"""Post-result sensitivity: flatten observable exposure after a feed or order fault."""
import json

import numpy as np
import pandas as pd

from experiments.poi_exit_reentry.replay import LATENCY_NS, load_native
from experiments.poi_route_risk.prepare import NS, clock
from .accounts import report
from .parent import MAP, OUT, digest


def close_branch(tape, start, side, risk, bell, visit):
    """Run from a live position. Timing of the first fault is a stopping time."""
    t = tape.t
    mark = tape.bid if side==1 else tape.ask
    available = tape.bid_size if side==1 else tape.ask_size
    bell_end = int(t.searchsorted(bell))
    end = min(int(tape.ends[tape.ends.searchsorted(start,side="right")]), bell_end)
    last = end-1
    silence_at = int(t[last]+15*NS)
    # At an equal-time valid publication 15s remains supported. A longer
    # absence exposes the fault before the next publication can be observed.
    if end<bell_end and t[end] <= silence_at:
        support_fault, reason = int(t[end]), "invalid_or_reset"
    else:
        support_fault, reason = silence_at, "silence_15s"
    deadline = int(t[start]+5400*NS)
    until = min(end,int(t.searchsorted(deadline-LATENCY_NS)))
    values = side*(mark[start:until]-mark[start])
    hits = np.flatnonzero((values<=-risk)|(values>=4*risk))
    if len(hits):
        k = int(hits[0])
        trigger = int(t[start+k])
        order = "stop" if values[k]<=-risk else "target"
        due = trigger+LATENCY_NS
    else:
        trigger = due = deadline
        order = "timer"
    if visit is not None and (visit+LATENCY_NS<due):
        trigger, due, order = visit, visit+LATENCY_NS, "close"
    i = int(t.searchsorted(due))
    normal = i<end and t[i]<=trigger+NS
    if normal:
        return dict(order=order,trigger_ns=trigger,fault="none",fault_ns=-1,
                    fault_order_due_ns=-1,forced=False,exit_ns=int(t[i]),
                    exit_nano=int(mark[i]),exit_qty=int(available[i]))
    fault = support_fault
    if trigger+NS < fault:
        fault, reason = trigger+NS, "order_wait_1s"
    exit_ns, px, qty = -1, None, 0
    if fault<bell:
        at = int(t.searchsorted(fault+LATENCY_NS))
        valid = np.flatnonzero((tape.group[at:bell_end]>=0) & (available[at:bell_end]>=1))
        if len(valid):
            i = at+int(valid[0])
            exit_ns, px, qty = int(t[i]), int(mark[i]), int(available[i])
    return dict(order=order if trigger<=fault else "protection_pending",
                trigger_ns=trigger if trigger<=fault else -1,
                fault=reason if fault<bell else "session_closed",fault_ns=fault if fault<bell else -1,
                fault_order_due_ns=fault+LATENCY_NS if fault<bell else -1,
                forced=exit_ns>0,exit_ns=exit_ns,exit_nano=px,exit_qty=qty)


def main():
    out = OUT/"recovery"
    out.mkdir(parents=True,exist_ok=True)
    primary = pd.read_parquet(OUT/"paths.parquet")
    revised = primary.copy()
    checks = []
    for day,group in primary[primary.parent_kind.eq("target")].groupby("date"):
        bell = clock(day,"17:00","America/New_York")
        tape = load_native(MAP/day/"quotes.parquet",int(group.parent_exit_ns.min()),bell-1)
        for r in group.itertuples():
            start = tape.at(r.parent_exit_ns,r.parent_exit_px,r.side,"protected position")
            for action in ("hold","close"):
                when = int(r.visit_ns) if action=="close" and r.eligible else None
                result = close_branch(tape,start,r.side,round(r.risk*NS),bell,when)
                old_ns = getattr(r,action+"_exit_ns")
                old_cash = getattr(r,action+"_cash")
                if pd.notna(old_cash):
                    assert result["fault"]=="none" and result["exit_ns"]==old_ns
                    assert result["exit_nano"]==round(getattr(r,action+"_exit_px")*NS)
                elif result["forced"]:
                    px = result["exit_nano"]/NS
                    cash = r.side*(px-r.entry_px)
                    revised.at[r.Index,action+"_exit_ns"] = result["exit_ns"]
                    revised.at[r.Index,action+"_exit_px"] = px
                    revised.at[r.Index,action+"_cash"] = cash
                    if action=="hold":
                        revised.at[r.Index,"hold_kind"] = "forced_liquidation"
                checks.append(dict(date=day,parent_ns=int(r.decision_ns),action=action,
                                   side=int(r.side),was_known=bool(pd.notna(old_cash)),
                                   new_cash=revised.at[r.Index,action+"_cash"],**result))
    checked = pd.DataFrame(checks)
    checked.to_parquet(out/"fill_checks.parquet",index=False)
    revised.to_parquet(out/"paths.parquet",index=False)
    (out/"receipt.json").write_text(json.dumps(dict(
        timing="Secondary execution sensitivity specified after seeing incomplete dates of primary test",
        input_sha256=digest(OUT/"paths.parquet"),immutable_model_sha256=digest(OUT/"model"/"close.joblib"),
        checked_known_protected_branches=int(checked.was_known.sum()),
        unchanged_non_target_parents=int(primary.parent_kind.ne("target").sum()),
        forced_branch_count=int(checked.forced.sum()),still_unknown=int(checked.new_cash.isna().sum()),
        first_fault="invalid/reset publication, 15s silence, or missing scheduled fill after 1s; earliest applies",
        recovery="first supported one-lot native publication at or after fault+100ms before 17:00 New York",
        units="one GC unit, USD/oz, no extra commission"),indent=2),encoding="utf-8")
    dates=[x["date"] for x in json.loads((OUT/"sources.json").read_text())]
    rates=pd.read_csv(OUT/"model"/"calibration_rates.csv")
    report(revised,dates,rates,out/"accounts")


if __name__=="__main__":
    main()
