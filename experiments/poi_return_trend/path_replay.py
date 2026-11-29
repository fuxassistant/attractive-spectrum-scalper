"""Measure returns from nested departures and executable choices at the first retest."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from experiments.adaptive_poi_route.build import OUT as PREVIOUS
from experiments.adaptive_poi_route.learn import daily_results, week_interval
from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT, NS, index_at

OUT = PREVIOUS.parent / "poi_return_trend"
DISTANCES = (2., 4., 8.)
SHORT = 600 * NS


@njit
def trace(raw, times, mid, segment, departure, side, center, deadline):
    """First outward crossings before a supported return, a jump or an outage."""
    reached = np.full(3, -1, dtype=np.int64)
    i = index_at(raw, times, segment, departure)
    if i < 0:
        return reached, departure, -2
    end = np.searchsorted(times, deadline, "left")
    for j in range(i, end):
        if segment[j] != segment[i]:
            return reached, times[j-1], -2
        stamp = max(departure, times[j])
        dis = side * (mid[j] - center)
        if abs(dis) <= .5 + 1e-8:
            return reached, stamp, 1
        if dis < -.5:
            return reached, stamp, -1
        for k in range(3):
            if reached[k] < 0 and dis >= DISTANCES[k] - 1e-8:
                reached[k] = stamp
    last = index_at(raw, times, segment, deadline-1)
    if last < 0 or segment[last] != segment[i]:
        return reached, min(deadline,raw[-1],times[end-1]+15*NS), -2
    return reached, deadline, 0


@njit
def persistence(raw,times,mid,seg,stamp,side,center,deadline):
    """First re-entry into or jump beyond the zone after a resolved retest."""
    i = index_at(raw,times,seg,stamp)
    if i < 0:
        return 0., "GAP"
    right = np.searchsorted(times,deadline,"left")
    for j in range(i,right):
        if seg[j] != seg[i]:
            return max(0.,(times[j-1]-stamp)/NS), "GAP"
        signed = (mid[j]-center)*side
        if signed <= .5+1e-8:
            if signed < -.5-1e-8:
                return (times[j]-stamp)/NS, "JUMP"
            return (times[j]-stamp)/NS, "BACK"
    end = index_at(raw,times,seg,deadline-1)
    if end < 0 or seg[end] != seg[i]:
        return max(0.,(times[right-1]-stamp)/NS), "GAP"
    return (deadline-stamp)/NS, "CLOCK"


def scan_day(group):
    day = group.day.iloc[0]
    data = tape(day)
    raw,t,b,a,seg = data
    mid = (b+a)/20.
    excursions, fills, durability = [], [], []
    for row in group.itertuples():
        times, stop, code = trace(raw,t,mid,seg,row.depart_ns,row.depart_side,row.center,row.deadline_ns)
        for radius, stamp in zip(DISTANCES, times):
            if stamp < 0:
                continue
            full = "RETURN" if code == 1 else ("NO_RETURN" if code == 0 else "UNKNOWN")
            ten = "SHORT_CLOCK"
            if row.deadline_ns >= stamp+SHORT:
                ten = "NO_RETURN" if stop > stamp+SHORT else full
            excursions.append(dict(event_id=row.event_id,day=day,split=row.split,bank=row.bank,kind=row.kind,
                radius=radius,stamp=int(stamp),observed_until=int(stop),clock_result=full,ten_min=ten))
        if row.bank != "clock" or row.return_ns < 0 or row.return_ns+LAT >= row.deadline_ns:
            continue
        if row.resolution_ns >= 0:
            exit_side = row.depart_side if row.hold_status=="HOLD" else -row.depart_side
            elapsed,status = persistence(raw,t,mid,seg,row.resolution_ns,exit_side,row.center,row.deadline_ns)
            durability.append(dict(event_id=row.event_id,day=day,split=row.split,kind=row.kind,
                role=row.hold_status,seconds_until_reentry_or_end=elapsed,status=status))
        for side in (-1, 1):
            v = evaluate_arm(data,row.return_ns,side,row.deadline_ns,
                             target=row.center+2*side,stop=row.center-2*side)
            fills.append(dict(event_id=row.event_id,day=day,split=row.split,signal_ns=row.return_ns,
                close_ns=row.deadline_ns,depart_side=row.depart_side,side=side,
                **{k:v[k] for k in ("entry_ns","exit_ns","entry_px","exit_px","known","status","pnl")}))
    return excursions, fills, durability


def paths():
    f = pd.read_parquet(OUT/"events.parquet")
    f = f[f.depart_ns > 0]
    distances, fills, durability = [], [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for exc,pay,dur in pool.map(scan_day, (g for _,g in f.groupby("day"))):
            distances.extend(exc)
            fills.extend(pay)
            durability.extend(dur)
    walks = pd.DataFrame(distances)
    walks.to_parquet(OUT/"distances.parquet",index=False)
    pd.DataFrame(fills).to_parquet(OUT/"fills.parquet",index=False)
    pd.DataFrame(durability).to_parquet(OUT/"role_duration.parquet",index=False)
    parts = []
    for horizon in ("ten_min","clock_result"):
        table = walks.groupby(["split","bank","radius",horizon]).size().unstack(fill_value=0)
        table = table.reindex(columns=["RETURN","NO_RETURN","UNKNOWN","SHORT_CLOCK"],fill_value=0)
        table["known_rate"] = table.RETURN / (table.RETURN+table.NO_RETURN)
        parts.append(table.reset_index().assign(horizon=horizon))
    pd.concat(parts).to_csv(OUT/"distance_rates.csv", index=False)


def trend_side(gap, slope):
    return np.where((gap > 0) & (slope > 0),1,np.where((gap < 0) & (slope < 0),-1,0))


def account(group):
    rows = []
    for _, day in group.groupby("day"):
        free = -1
        for row in day.sort_values(["signal_ns","event_id"]).itertuples():
            if row.signal_ns >= free:
                rows.append(dict(event_id=row.event_id,day=row.day,pnl=row.pnl,side=row.side))
                # A missing settlement at this retest blocks further exposure that day.
                free = row.exit_ns if row.known else np.iinfo(np.int64).max
    return pd.DataFrame(rows,columns=["event_id","day","pnl","side"])


def portfolios():
    fills = pd.read_parquet(OUT/"fills.parquet")
    f = pd.read_parquet(OUT/"enriched.parquet").set_index("event_id",verify_integrity=True)
    sma = trend_side(f.return_sma20_gap_usd, f.return_sma20_slope5_usd)
    vwap = trend_side(f.return_vwap20_gap_usd,f.return_vwap20_slope5_usd)
    both = np.where(sma == vwap,sma,0)
    schemes = dict(role=f.depart_side, lose_role=-f.depart_side, sma=sma, vwap=vwap, consensus=both,
                   consensus_role=np.where(both!=0,f.depart_side,0),
                   consensus_loss=np.where(both!=0,-f.depart_side,0))
    coverage = pd.read_csv(PREVIOUS/"coverage.csv")
    stats, days, opened = [], [], []
    for name, sides in schemes.items():
        desired = pd.Series(sides,index=f.index)
        chosen = fills[fills.event_id.map(desired) == fills.side]
        for split,dates in coverage.groupby("split"):
            proposals = chosen[chosen.split==split]
            ledger = account(proposals)
            daily = daily_results(ledger,dates.day)
            lo,hi,_ = week_interval(daily.net)
            stats.append(dict(split=split,policy=name,proposed=len(proposals),submitted=len(ledger),
                dates=len(daily),complete=daily.net.count(),unknown=daily.unknown.sum(),
                full_net=daily.net.sum(min_count=len(daily)),complete_net=daily.net.sum(),
                ci_low_mean=lo,ci_high_mean=hi))
            days.append(daily.reset_index().assign(policy=name,split=split))
            opened.append(ledger.assign(policy=name,split=split))
    pd.DataFrame(stats).to_csv(OUT/"retest_scores.csv",index=False)
    pd.concat(days).to_csv(OUT/"retest_daily.csv",index=False)
    pd.concat(opened).to_parquet(OUT/"retest_ledger.parquet",index=False)


if __name__ == "__main__":
    import sys
    {"paths":paths,"portfolios":portfolios}[sys.argv[1]]()
