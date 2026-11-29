"""Causal clock POI encounters. Prices are GC midpoint USD per troy ounce.

Each physical zone is selected once per side, bank and interval. Results describe
observed midpoint ordering, not trade fill probabilities. All clocks are UTC ns.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from experiments.adaptive_poi_route.build import catalog, eligible_births, read_births
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.calendar import market_clocks
from experiments.landmark_level_routes.paths import NS, index_at
from experiments.landmark_regimes.calendar import session

OUT = Path(__file__).resolve().parents[2] / "research_results/poi_return_trend"
MIN = 60*NS


@njit(cache=True, nogil=True)
def _path(t, mid, seg, left, end, origin, center, full, excursion):
    # Coordinates in twentieths of a dollar. The half-dollar band is ±10.
    touch = depart = revisit = resolved = -1
    direction = resolved_side = 0
    jump = False
    max_excursion = 0
    approach_side = 1 if center > mid[left] else -1
    for i in range(left,end):
        if seg[i] != seg[left]:
            full = False
            break
        stamp = max(origin,t[i])
        delta = mid[i] - center
        if touch < 0:
            if abs(delta) <= 10:
                touch = stamp
            elif delta*approach_side > 10:
                jump = True
                break
        elif depart < 0:
            if abs(delta) >= excursion:
                depart = stamp
                direction = 1 if delta > 0 else -1
                max_excursion = abs(delta)
        elif revisit < 0:
            if abs(delta) <= 10:
                revisit = stamp
            elif delta*direction < -10:
                jump = True
                break
            else:
                max_excursion = max(max_excursion, abs(delta))
        elif abs(delta) >= excursion:
            resolved = stamp
            resolved_side = 1 if delta > 0 else -1
            break
    return touch, depart, revisit, resolved, direction, resolved_side, approach_side, jump, full, max_excursion


def route(t, mid, seg, left, end, origin, center, full, excursion):
    hit, out, back, resolved, side, resolved_side, approach_side, jump, complete, far = _path(
        t,mid,seg,left,end,origin,center,full,excursion)
    def unfinished(status):
        return status if complete else "GAP"
    approach = "TOUCH" if hit >= 0 else "JUMP" if jump else unfinished("MISS")
    departure = ret = hold = "NA"
    if hit >= 0:
        departure = ("PASS" if side == approach_side else "BOUNCE") if out >= 0 else unfinished("NONE")
    if out >= 0:
        ret = "RETURN" if back >= 0 else "JUMP" if jump else unfinished("NO_RETURN")
    if back >= 0:
        hold = ("HOLD" if side == resolved_side else "FAIL") if resolved >= 0 else unfinished("UNRESOLVED")
    return dict(touch_ns=hit, depart_ns=out, return_ns=back, resolution_ns=resolved,
                depart_side=side, approach_status=approach, depart_status=departure,
                return_status=ret, hold_status=hold, return_max_excursion=far/20 if back>=0 else np.nan)


@njit(cache=True, nogil=True)
def prior_visits(t, mid, left, end, start, until, center):
    visits = 0
    dwell = 0
    armed = True
    for i in range(left,end+1):
        distance = abs(mid[i]-center)
        if distance >= 40:
            armed = True
        if distance <= 10:
            if armed:
                visits += 1
                armed = False
            after = until if i == end else min(t[i+1],until)
            dwell += max(0,after-max(start,t[i]))
    return visits,dwell/NS


def select_maps(births, mid, origin):
    visible = births[births.published.le(origin)]
    zones = []
    for bank, part in visible.groupby("bank",sort=False):
        offsets = part.bin.to_numpy()*.5 - mid
        for side in (-1,1):
            eligible = (side*offsets >= 2.-1e-8) & (side*offsets <= 12.+1e-8)
            if not eligible.any():
                continue
            distance = np.min(side*offsets[eligible])
            same = part[np.abs(side*offsets-distance)<1e-8]
            newest = same[same.published.eq(same.published.max())]
            kinds = sorted(set(newest.kind))
            zones.append(dict(bank=bank, center=float(same.bin.iloc[0])*.5, side=side, distance=distance,
                       published_ns=int(newest.published.iloc[0]), source="+".join(sorted(set(newest.source))),
                       kind=kinds[0] if len(kinds)==1 else "mixed", latest_kinds="+".join(kinds),
                       age_min=(origin-newest.published.iloc[0])/MIN, prior_births=len(same),
                       prior_days=same.day.nunique(), prior_kinds=same.kind.nunique()))
    return zones


def approaches(data,mid,center,stamp):
    raw,t,_,_,seg = data
    i = index_at(raw,t,seg,stamp)
    if i < 0:
        return np.nan, np.nan
    result = []
    for minutes in (1,5):
        j = index_at(raw,t,seg,stamp-minutes*MIN)
        result.append((abs(mid[j]-center)-abs(mid[i]-center))/20 if j>=0 and seg[j]==seg[i] else np.nan)
    return tuple(result)


def one_day(day, source, births, data=None):
    data = tape(day) if data is None else data
    raw,t,bid,ask,seg = data
    mid = bid+ask
    births = eligible_births(day,source["symbol"],births)
    split = "train" if day<"2026-04-01" else "cal" if day<"2026-06-01" else "test"
    close = pd.Timestamp(day+" 16:00",tz="America/New_York").value
    clocks = [(n,s) for n,s in market_clocks(day) if n<close]+[(close,"NY16")]
    rows, sensitivity, slots = [], [], []
    for (start,name),(deadline,next_clock) in zip(clocks,clocks[1:]):
        origin = start+5*MIN
        if origin < int(source["selection_available_ns"]) or origin >= deadline:
            continue
        i = index_at(raw,t,seg,origin)
        receipt = dict(day=day,split=split,origin_ns=origin,clock=name,next_clock=next_clock,
                       origin_supported=i>=0,selected=0)
        slots.append(receipt)
        if i<0:
            continue
        stop = int(t.searchsorted(deadline,"left"))
        end = index_at(raw,t,seg,deadline-1)
        full = end>=0 and seg[end]==seg[i]
        phase = str(session(np.array([origin]), day)[0])
        j = index_at(raw,t,seg,origin-60*MIN)
        picks = select_maps(births, mid[i]/20.,origin)
        receipt["selected"] = len(picks)
        for pick in picks:
            center = round(pick["center"]*20)
            eid = f"{day}_{origin}_{pick['bank']}_{pick['side']:+d}"
            row = dict(event_id=eid,day=day,symbol=source["symbol"],split=split,
                       clock=name,next_clock=next_clock,origin_ns=origin,deadline_ns=deadline,
                       phase=phase,origin_mid=mid[i]/20.,spread=(ask[i]-bid[i])/10.,**pick)
            row["prior_60m_visits"], row["prior_60m_dwell_s"] = (
                prior_visits(t,mid,j,i,origin-60*MIN,origin,center)
                if j>=0 and seg[j]==seg[i] else (np.nan,np.nan))
            row["approach_1m"],row["approach_5m"] = approaches(data,mid,center,origin)
            row.update(route(t,mid,seg,i,stop,origin,center,full,40))
            for stage in ("touch","depart","return"):
                stamp = row[stage+"_ns"]
                row[stage+"_approach_1m"],row[stage+"_approach_5m"] = (
                    approaches(data,mid,center,stamp) if stamp>=0 else (np.nan,np.nan))
            row["depart_elapsed_s"] = (row["depart_ns"]-row["touch_ns"])/NS if row["depart_ns"]>=0 else np.nan
            row["return_elapsed_s"] = (row["return_ns"]-row["depart_ns"])/NS if row["return_ns"]>=0 else np.nan
            rows.append(row)
            for units in (20,80):
                sensitivity.append(dict(event_id=eid,excursion_usd=units/20,
                        **route(t,mid,seg,i,stop,origin,center,full,units)))
    return rows, sensitivity, slots


def run(days=None, output=OUT, workers=3):
    sources = catalog()
    births = read_births(sources)
    days = sorted(days or sources)
    rows, sensitivity, slots = [],[],[]
    with ThreadPoolExecutor(workers) as pool:
        for n,(rr,ss,cs) in enumerate(pool.map(lambda d:one_day(d,sources[d],births),days),1):
            rows.extend(rr); sensitivity.extend(ss); slots.extend(cs)
            if n%25==0: print(n, len(rows),flush=True)
    out = Path(output)
    out.mkdir(parents=True,exist_ok=True)
    events = pd.DataFrame(rows).sort_values(["origin_ns","bank","side"])
    assert events.event_id.is_unique and (events.published_ns<=events.origin_ns).all()
    for name,df in [("events",events),("paths_sensitivity",pd.DataFrame(sensitivity)),("slot_coverage",pd.DataFrame(slots))]:
        tmp=out/(name+".partial")
        df.to_parquet(tmp,index=False,compression="zstd")
        tmp.replace(out/(name+".parquet"))
    print(f"{len(days)} days, {len(rows)} events",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", nargs="+")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    run(args.days,args.output,args.workers)
