"""Research-only continuation of the original position from one published POI to another."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numba import njit
from sklearn.tree import DecisionTreeRegressor, export_text

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT, NS, index_at
from .build import OUT, catalog, eligible_births, read_births
from .learn import daily_results, week_interval

FEATURES = ["seconds_to_touch", "advance_over_initial_risk", "next_over_new_risk"]


@njit(cache=True)
def continue_open(raw, times, bid, ask, segment, stamp, side, target, stop, deadline):
    """The actor already holds the position. Charge only the eventual liquidation."""
    at = index_at(raw, times, segment, stamp)
    if at < 0:
        return -1, -1, np.nan, -1
    trigger, why = deadline, 0
    for i in range(at, np.searchsorted(times, deadline, "left")):
        if segment[i] != segment[at]:
            return -1, -1, np.nan, -1
        mark = (bid[i] if side > 0 else ask[i]) / 10.
        if side * (mark - stop) <= 1e-8:
            trigger, why = max(stamp, times[i]), 1
            break
        if side * (mark - target) >= -1e-8:
            trigger, why = max(stamp, times[i]), 2
            break
    arrival = trigger + LAT
    last = index_at(raw, times, segment, arrival)
    if last < at or segment[last] != segment[at]:
        return trigger, -1, np.nan, -1
    mark = (bid[last] if side > 0 else ask[last]) / 10.
    return trigger, arrival, mark, why


def next_zone(births, side, contact_ns, mark, first_lip, guard, bank="clock"):
    visible = births[(births.bank == bank) & (births.published <= contact_ns)].copy()
    visible["lip"] = visible.bin * .5 - side * .5
    visible["remaining"] = side * (visible.lip - mark)
    # Zones extend 0.50 on each side of the half-dollar center.
    distinct = side * (visible.lip - first_lip) > 1. + 1e-8
    viable = visible[distinct & (visible.remaining >= guard - 1e-8)]
    if viable.empty:
        return np.nan, -1
    chosen = viable.sort_values(["remaining", "published"], ascending=[True, False]).iloc[0]
    return chosen.lip, int(chosen.published)


def touches(group, births):
    day = group.day.iloc[0]
    bank = eligible_births(day, group.symbol.iloc[0], births)
    data = tape(day)
    raw, times, bid, ask, segment = data
    records = []
    for row in group.itertuples():
        stamp, side = row.trigger_ns, row.side
        idx = index_at(raw, times, segment, stamp)
        if idx < 0:
            raise ValueError("first touch without a supported quote")
        mark = (bid[idx] if side > 0 else ask[idx]) / 10.
        target, published = next_zone(bank, side, stamp, mark, row.poi_target, row.guard_distance)
        if not np.isfinite(target):
            continue
        new_stop = row.poi_target - side * row.guard_distance
        risk = side * (row.entry_px - row.stop_px)
        new_risk = side * (mark - new_stop)
        if min(risk, new_risk) <= 0 or published > stamp:
            raise ValueError("unsupported contact geometry")
        trigger, exit_ns, exit_px, why = continue_open(*data, stamp, side, target, new_stop, row.next_clock_ns)
        shifted, _ = next_zone(bank, side, stamp, mark, row.poi_target, row.guard_distance, bank="shift")
        shifted_exit, shifted_cash = row.exit_ns, row.pnl
        if np.isfinite(shifted):
            _, shifted_exit, shifted_px, _ = continue_open(*data, stamp, side, shifted, new_stop, row.next_clock_ns)
            shifted_cash = side*(shifted_px-row.entry_px)
        records.append(dict(candidate_id=row.candidate_id, day=day, split=row.split, signal_ns=row.signal_ns,
            contact_ns=stamp, side=side, entry_px=row.entry_px, first_lip=row.poi_target,
            contact_liquid=mark, second_lip=target, second_published_ns=published, moved_stop=new_stop,
            seconds_to_touch=(stamp-row.signal_ns)/NS, advance_over_initial_risk=side*(mark-row.entry_px)/risk,
            next_over_new_risk=side*(target-mark)/new_risk, close_cash=row.pnl, hold_trigger=trigger,
            hold_exit=exit_ns, hold_cash=side*(exit_px-row.entry_px),
            shifted_lip=shifted, shifted_exit=shifted_exit, shifted_cash=shifted_cash,
            end_cause={-1:"UNKNOWN",0:"CLOCK",1:"LOST_ZONE",2:"NEXT_ZONE"}[why]))
    return records


def decide(frame):
    mature = (frame.split == "train") & frame.close_cash.notna() & frame.hold_cash.notna()
    horizon = pd.Timestamp("2026-04-01", tz="UTC").value
    mature &= (frame.hold_exit < horizon) & (frame.contact_ns + LAT < horizon)
    train = frame[mature]
    target = train.hold_cash - train.close_cash
    if len(train) < 60:
        estimate = float(target.mean()) if len(train) else 0.
        return np.repeat(estimate, len(frame)), {"train":len(train), "constant":estimate}
    tree = DecisionTreeRegressor(max_depth=1, min_samples_leaf=30, random_state=20261128)
    tree.fit(train[FEATURES], target)
    return tree.predict(frame[FEATURES]), {"train":len(train), "tree":export_text(tree, feature_names=FEATURES)}


def run():
    x = pd.read_parquet(OUT / "candidates.parquet")
    y = pd.read_parquet(OUT / "outcomes.parquet")
    routes = x.merge(y[y.arm == "poi_edge_clock"][["candidate_id","status","entry_ns","entry_px","stop_px",
                              "exit_ns","trigger_ns","pnl","known"]], on="candidate_id", validate="one_to_one")
    routes = routes[routes.poi_target.notna()].sort_values(["day","signal_ns","candidate_id"])
    # The replay records the touch from market state even if the +100 ms cash mark is lost.
    touched = ((routes.status == "TAKE") | ((routes.status == "GAP") &
               (routes.trigger_ns >= routes.entry_ns) & (routes.trigger_ns < routes.next_clock_ns)))
    groups = []
    for _, g in routes[touched].groupby("day"):
        # For an unfilled barrier request the original record lacks the barrier type.
        # Determine it from the published trigger quote, before using any settlement.
        if (g.status == "GAP").any():
            raw, times, bid, ask, segment = tape(g.day.iloc[0])
            g = g.copy()
            keep = []
            for row in g.itertuples():
                i = index_at(raw,times,segment,row.trigger_ns)
                mark = (bid[i] if row.side == 1 else ask[i]) / 10. if i >= 0 else np.nan
                keep.append(row.side * (mark - row.poi_target) >= -1e-8)
            g = g[keep]
        if len(g):
            groups.append(g)
    births = read_births(catalog())
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = [r for chunk in pool.map(lambda group:touches(group,births),groups) for r in chunk]
    frame = pd.DataFrame(rows)
    frame["expected_advantage"], spec = decide(frame)
    frame.to_parquet(OUT / "contact_decisions.parquet", index=False)
    (OUT / "contact_tree.json").write_text(json.dumps(spec,indent=2), encoding="utf-8")
    merged = routes.merge(frame[["candidate_id","expected_advantage","hold_exit","hold_cash",
                                 "shifted_lip","shifted_cash","shifted_exit"]],
                          how="left",validate="one_to_one")
    cov = pd.read_csv(OUT / "coverage.csv")
    stats, all_days = [], []
    for split, part in merged.groupby("split"):
        for policy in ("take_first","seek_second","learn_at_touch","shifted_second"):
            records = []
            for day, g in part.groupby("day"):
                free = -1
                for row in g.itertuples():
                    if row.signal_ns < free or row.status == "NO_TIME":
                        continue
                    hold = np.isfinite(row.expected_advantage) and (
                        policy == "seek_second" or (policy == "learn_at_touch" and row.expected_advantage > 0))
                    finish = row.hold_exit if hold else row.exit_ns
                    cash = row.hold_cash if hold else row.pnl
                    if policy == "shifted_second" and np.isfinite(row.shifted_lip):
                        hold, finish, cash = True, row.shifted_exit, row.shifted_cash
                    free = int(finish if np.isfinite(cash) else row.close_ns)
                    records.append(dict(day=day,pnl=cash,held=int(hold)))
            trades = pd.DataFrame(records)
            daily = daily_results(trades,cov.loc[cov.split == split,"day"])
            lo, hi, _ = week_interval(daily.net)
            stats.append(dict(split=split,policy=policy,trades=len(trades),held=trades.held.sum(),
                dates=len(daily),complete_dates=daily.net.count(),net=daily.net.sum(min_count=len(daily)),
                on_complete=daily.net.sum(),mean_low=lo,mean_high=hi))
            all_days.append(daily.reset_index().assign(split=split,policy=policy))
    pd.DataFrame(stats).to_csv(OUT / "contact_scores.csv",index=False)
    pd.concat(all_days).to_csv(OUT / "contact_days.csv",index=False)


if __name__ == "__main__":
    run()
