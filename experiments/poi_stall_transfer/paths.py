"""Build protected branches for every selected parent, with isolated decision inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.poi_exit_reentry.replay import LATENCY_NS, load_native
from experiments.poi_route_risk.prepare import NS, clock
from experiments.poi_selfcrit_90.economics import HORIZON, bracket, market_fill
from .model import FEATURES, first_stall, load_model, score_close


OUT = Path("research_results/poi_stall_transfer")


def live_at_decision(tape, parent, when, bell):
    """Test outstanding protection using only publications through the decision."""
    origin = int(parent.exit_ns)
    deadline = origin + HORIZON
    if when < origin or when >= min(deadline, bell):
        return False
    start = tape.at(origin, parent.exit_px, parent.side, "first take")
    last = int(tape.t.searchsorted(when, side="right") - 1)
    if tape.group[start] != tape.group[last] or when - tape.t[last] > 15 * NS:
        return False
    # The mechanically prescheduled timer has priority in its last latency window.
    stop = min(last + 1, int(tape.t.searchsorted(deadline - LATENCY_NS)))
    mark = tape.bid if parent.side == 1 else tape.ask
    path = (mark[start:stop] - mark[start]) * parent.side
    risk = round(parent.g_risk * NS)
    return not np.any((path <= -risk) | (path >= 4 * risk))


def alternatives(tape, parent, when, bell):
    start = tape.at(parent.exit_ns, parent.exit_px, parent.side, "first take")
    end = min(int(tape.ends[tape.ends.searchsorted(start, side="right")]),
              int(tape.t.searchsorted(bell)))
    mark = tape.bid if parent.side == 1 else tape.ask
    _, h, kind = bracket(tape.t, mark, start, end, mark[start], parent.side,
                         round(parent.g_risk * NS), parent.exit_ns + HORIZON, bell)
    c = market_fill(tape.t, when + LATENCY_NS, when, end) if when is not None else -1
    deadline = parent.exit_ns + HORIZON
    if when is not None and deadline < bell:
        timer = market_fill(tape.t, deadline, deadline, end)
        if timer >= 0 and (c < 0 or timer < c):
            # The old timer can fill before CLOSE is delivered. An earlier
            # unsupported CLOSE remains unknown once its own wait has expired.
            if c >= 0 or tape.t[timer] <= when + NS:
                c = timer
    result = {"hold_kind": kind}
    for name, i in [("hold", h), ("close", c)]:
        result[name + "_exit_ns"] = int(tape.t[i]) if i >= 0 else -1
        result[name + "_exit_px"] = mark[i] / NS if i >= 0 else np.nan
        result[name + "_cash"] = (parent.parent_cash + parent.side * (mark[i] - mark[start]) / NS
                                 if i >= 0 else np.nan)
    return result


def build(parents, directory, model):
    records, prefixes = [], []
    for day, rows in parents.groupby("date", sort=True):
        targets = rows.loc[rows.exit_kind.eq("target")]
        bell = clock(day, "17:00", "America/New_York")
        if len(targets):
            folder = directory / "map" / day
            seconds = pd.read_parquet(folder / "seconds.parquet", columns=["t", "bid", "ask", "seg"])
            tape = load_native(folder / "quotes.parquet", int(targets.exit_ns.min()),
                               min(bell - 1, int(targets.exit_ns.max()) + HORIZON + NS))
        for row in rows.itertuples(index=False):
            parent_end = int(row.exit_ns) if pd.notna(row.exit_ns) else -1
            rec = dict(date=day, decision_ns=int(row.decision_ns), side=row.side,
                       parent_cash=row.parent_cash, parent_exit_ns=parent_end,
                       parent_kind=row.exit_kind, entry_ns=row.entry_ns, entry_px=row.entry_px,
                       target_zone=row.target_zone, risk=row.g_risk, parent_exit_px=row.exit_px,
                       hold_kind=row.exit_kind, hold_exit_ns=parent_end, hold_cash=row.parent_cash,
                       hold_exit_px=row.exit_px, close_exit_ns=parent_end, close_cash=row.parent_cash,
                       close_exit_px=row.exit_px, visit_ns=-1, eligible=False, model_close=False,
                       lag_min=np.nan, spread_r=np.nan, score_r=np.nan)
            if row.exit_kind == "target":
                kwargs = dict(tp_ns=parent_end, side=row.side, target_zone=row.target_zone,
                              risk=row.g_risk, deadline_ns=bell)
                observed = first_stall(seconds, **kwargs)
                when = None
                if observed is not None:
                    stamp, features = observed
                    rec["first_stall_ns"] = stamp
                    if live_at_decision(tape, row, stamp, bell):
                        # Rebuild from a physically truncated feature stream and forbid any
                        # discrepancy in either clock or values before obtaining the payout.
                        cropped = first_stall(seconds.loc[seconds.t <= stamp], **kwargs)
                        if cropped is None or cropped[0] != stamp:
                            raise ValueError("stall clock depends on later quotes")
                        np.testing.assert_array_equal([features[k] for k in FEATURES],
                                                      [cropped[1][k] for k in FEATURES])
                        score = score_close(model, cropped[1])
                        when = int(stamp)
                        rec.update(eligible=True, model_close=score > 0, visit_ns=when,
                                   lag_min=features["lag_min"], score_r=score,
                                   spread_r=features["x_spread"] / row.g_risk)
                        prefixes.append(dict(date=day, decision_ns=rec["decision_ns"], visit_ns=when,
                                             last_input_ns=int(seconds.loc[seconds.t <= stamp,"t"].iat[-1]),
                                             score_r=score, **features))
                rec.update(alternatives(tape, row, when, bell))
                if when is None:
                    for field in ("cash","exit_ns","exit_px"):
                        rec["close_" + field] = rec["hold_" + field]
            rec.setdefault("first_stall_ns", -1)
            records.append(rec)
    path_columns = ["date","decision_ns","side","parent_cash","parent_exit_ns","parent_kind",
                    "entry_ns","entry_px","target_zone","risk","parent_exit_px","hold_kind",
                    "hold_exit_ns","hold_cash","hold_exit_px","close_exit_ns","close_cash",
                    "close_exit_px","visit_ns","eligible","model_close","lag_min","spread_r",
                    "score_r","first_stall_ns"]
    return pd.DataFrame(records, columns=path_columns), pd.DataFrame(prefixes, columns=[
        "date","decision_ns","visit_ns","last_input_ns","score_r",*FEATURES])


def main():
    parents = pd.read_parquet(OUT / "parents.parquet")
    if parents.decision_ns.duplicated().any():
        raise ValueError("the frozen parent permits one slot per unique clock")
    paths, prefixes = build(parents, OUT, load_model())
    paths.to_parquet(OUT / "paths.parquet", index=False)
    prefixes.to_parquet(OUT / "decision_prefixes.parquet", index=False)
    decisions = paths.loc[paths.eligible.astype(bool)].copy()
    decisions["time_utc"] = pd.to_datetime(decisions.visit_ns, unit="ns", utc=True)
    decisions["choice"] = np.where(decisions.model_close, "CLOSE", "HOLD")
    decisions["close_minus_hold"] = decisions.close_cash - decisions.hold_cash
    decisions[["time_utc","side","risk","lag_min","score_r","choice","entry_px",
               "parent_exit_px","close_exit_px","hold_exit_px","hold_kind","close_cash",
               "hold_cash","close_minus_hold"]].round(6).to_csv(OUT / "decisions.csv",index=False)
    audit = dict(parents=len(parents), target_parents=int(parents.exit_kind.eq("target").sum()),
                 eligible=len(prefixes), prefix_rechecks=len(prefixes),
                 fields=list(FEATURES), latest_input_le_decision=bool(
                     (prefixes.last_input_ns <= prefixes.visit_ns).all()))
    (OUT / "prefix_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(audit)


if __name__ == "__main__":
    main()
