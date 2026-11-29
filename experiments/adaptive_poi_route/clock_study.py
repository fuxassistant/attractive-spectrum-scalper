"""Fit a first-barrier clock on training history and replay its next-clock alternatives."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at, LAT, NS
from .eta import ResolutionClock, geometry_units, retain_position
from .replay import evaluate_arm

OUT = Path(__file__).resolve().parents[2] / "research_results/adaptive_poi_route"
BASE_ARM = "poi_edge_clock"


def last_observed(data, arrival, deadline):
    raw, clock, _, _, seg = data
    i = index_at(raw, clock, seg, int(arrival))
    if i < 0:
        return None
    end = min(len(clock), clock.searchsorted(deadline, side="right"))
    breaks = np.flatnonzero(seg[i:end] != seg[i])
    j = i + breaks[0] - 1 if len(breaks) else end - 1
    return max(int(arrival), min(int(deadline), int(clock[j])))


def source_geometry(row):
    stop = row.edge - row.side * row.guard_distance
    opening_quote = row.decision_ask if row.side > 0 else row.decision_bid
    return geometry_units(row.side, opening_quote, row.poi_target, stop, row.median_minute_range)


def get_history(x, y):
    data = x[x.split.eq("train") & x.poi_target.notna()].merge(
        y[y.arm.eq("poi_edge_session")], on="candidate_id", suffixes=("", "_y"), validate="one_to_one")
    rows = []
    for day, g in data.groupby("day"):
        book = None
        for row in g.itertuples():
            if row.entry_ns < 0:
                continue
            if row.known:
                last = int(row.trigger_ns)
            elif row.trigger_ns >= row.entry_ns:
                last = int(row.trigger_ns)
            else:
                if book is None:
                    book = tape(day)
                last = last_observed(book, row.entry_ns, row.deadline_ns)
            if last is None or last < row.entry_ns:
                continue
            if last >= pd.Timestamp("2026-04-01",tz="UTC").value:
                raise ValueError("unmatured training route")
            reached = row.status in ("TAKE", "STOP") or (
                row.status == "GAP" and row.entry_ns <= row.trigger_ns < row.deadline_ns)
            rows.append(dict(day=day,candidate_id=row.candidate_id,units=source_geometry(row),
                             elapsed_s=(last-row.signal_ns)/NS,event=reached,
                             status=row.status,known_ns=last))
    return pd.DataFrame(rows, columns=["day","candidate_id","units","elapsed_s","event","status","known_ns"])


def measure(data, row, base, seconds, allow_hold):
    stop = row.edge-row.side*row.guard_distance
    horizon = int(row.next_clock_ns)
    if np.isfinite(seconds):
        # The putative entry must have occurred before a management action can be requested.
        budget = max(LAT+1, int(np.ceil(seconds*NS)))
        horizon = min(horizon, int(row.signal_ns)+budget)
    if horizon == row.next_clock_ns:
        return base, horizon, "ordinary_exit"
    # A barrier observed at the review gets priority even if its later fill is missing.
    if 0 <= base["trigger_ns"] <= horizon:
        return base, horizon, "before_review"
    raw, clock, bid, ask, seg = data
    review_index = index_at(raw, clock, seg, horizon)
    entry_index = index_at(raw, clock, seg, row.signal_ns + LAT)
    if (base["entry_ns"] < 0 or review_index < 0 or entry_index < 0
            or seg[review_index] != seg[entry_index]):
        return base, horizon, "before_review"
    if allow_hold and retain_position(row.side, base["entry_px"], row.edge,
                                      bid[review_index] / 10., ask[review_index] / 10.):
        return base, horizon, "keep"
    q = evaluate_arm(data, row.signal_ns, row.side, horizon, target=row.poi_target, stop=stop)
    return q, horizon, "close_at_review"


def one_account(f):
    result=[]
    for day,g in f.groupby("day",sort=True):
        busy=-1
        for row in g.sort_values(["signal_ns","candidate_id"]).itertuples():
            if row.signal_ns < busy:
                continue
            if row.status == "NO_TIME":
                continue
            busy=row.exit_ns if row.known else row.close_ns
            result.append(dict(day=day,candidate_id=row.candidate_id,pnl=row.pnl,known=row.known))
    return pd.DataFrame(result,columns=["day","candidate_id","pnl","known"])


def run():
    x=pd.read_parquet(OUT/"candidates.parquet")
    y=pd.read_parquet(OUT/"outcomes.parquet")
    hist=get_history(x,y)
    hist.to_csv(OUT/"clock_train.csv",index=False)
    model=ResolutionClock.fit(hist)
    def seconds_or_none(v):return float(v) if np.isfinite(v) else None
    (OUT/"clock_fit.json").write_text(json.dumps(dict(
        geometry_quartiles=model.boundaries.tolist(),global_seconds=seconds_or_none(model.global_s),
        group_seconds={k:seconds_or_none(v) for k,v in model.local_s.items()},support=model.support,
        train_rows=len(hist),days=hist.day.nunique(),barriers=int(hist.event.sum()),
        censored=int((~hist.event).sum()),missing_median="retain original calendar deadline"),indent=2),encoding="utf8")
    labels=y[y.arm==BASE_ARM].set_index("candidate_id",verify_integrity=True)
    rows=[]
    for day,group in x[~x.split.eq("train")&x.poi_target.notna()].groupby("day",sort=True):
        data=tape(day)
        for row in group.itertuples():
            base=labels.loc[row.candidate_id].to_dict()
            units=source_geometry(row)
            secs,cell=model.estimate(units)
            for name,span,hold in [(BASE_ARM,np.inf,False),("global_clock",model.global_s,False),
                     ("geometry_clock",secs,False),("geometry_review",secs,True)]:
                out,when,decision=measure(data,row,base,span,hold)
                rows.append(dict(candidate_id=row.candidate_id,day=day,split=row.split,arm=name,signal_ns=row.signal_ns,
                    close_ns=row.close_ns,units=units,cell=cell,budget_s=span,review_ns=when,decision=decision,
                    **{k:out[k] for k in ("entry_ns","entry_px","trigger_ns","exit_ns","exit_px","pnl","status","known")}))
    frame=pd.DataFrame(rows)
    frame.to_parquet(OUT/"clock_replay.parquet",index=False)
    summary=[]; days=[]; counts=pd.read_csv(OUT/"coverage.csv")
    for (sp,arm),g in frame.groupby(["split","arm"]):
        account=one_account(g)
        summary.append(dict(split=sp,arm=arm,candidates=len(g),known=int(g.known.sum()),mean_known=g.loc[g.known,'pnl'].mean(),
             actual_reviews=int(g.decision.isin(["close_at_review","keep"]).sum()),kept=int(g.decision.eq("keep").sum()),
             occupied_slots=len(account),account_unknown=int((~account.known.astype(bool)).sum()),known_pnl=account.pnl.sum()))
        calendar=counts[counts.split==sp].day.unique() if "split" in counts else sorted(x[x.split==sp].day.unique())
        for day in calendar:
            trades=account[account.day==day]
            days.append(dict(split=sp,arm=arm,day=day,known_pnl=trades.pnl.sum(),unknown=int(trades.pnl.isna().sum())))
    pd.DataFrame(summary).to_csv(OUT/"clock_scores.csv",index=False)
    pd.DataFrame(days).to_csv(OUT/"clock_days.csv",index=False)


if __name__=="__main__":
    run()
