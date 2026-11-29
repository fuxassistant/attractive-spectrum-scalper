"""Causal POI landmark table after an observed historical take-profit fill.

First-event labels use the parent's one-second supported BBO midpoint grid.
The historical fill and the trade simulations live on the native quote clock.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.poi_route_risk.build import renko_features
from experiments.poi_route_risk.memory import interactions
from experiments.poi_route_risk.prepare import CACHE, NS, SCALES, clock


OUT = Path("research_results/poi_selfcrit_90")
PARENTS = Path("research_results/poi_exit_reentry/origins.parquet")
LAGS = (0, 1, 3, 5, 10, 20, 30, 45, 60)
HORIZON = 90 * 60 * NS
IDENTITY = ["date", "exit_ns", "side", "target_zone"]
META = ["date", "symbol", "split", "side", "selected", "episode_id",
        "entry_ns", "entry_px", "exit_px", "parent_cash", "decision_ns",
        "seg", "origin_id", "planned_risk", "width"]


def next_poi(z, when, side, center, price):
    candidates = z.loc[(z.t <= when) & (z.sc >= 200), "center"].to_numpy()
    candidates = candidates[((candidates-center)*side >= 2.) & ((candidates-price)*side >= 1.5)]
    return candidates[np.argmin((candidates-center)*side)] if len(candidates) else np.nan


def first_confirmation(mask, dwell=30):
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    accepted = starts[ends-starts+1 >= dwell]
    return int(accepted[0]+dwell-1) if len(accepted) else None


def first_outcome(times, mid, seg, origin, deadline, bell, group, side, b, c):
    start, end = times.searchsorted([origin, min(deadline, bell)], side="right")
    invalid = np.flatnonzero(seg[start:end] != group)
    if len(invalid):
        end = start + int(invalid[0])
    if end <= start:
        return "UNKNOWN", -1, int(origin)
    last = int(times[end-1])
    relative = (mid[start:end] - b) * side
    back = first_confirmation(relative <= -1.)
    forward = first_confirmation(relative >= (c-b)*side - .5)
    hits = [(i, name) for i, name in ((back, "RETURN"), (forward, "CONTINUE")) if i is not None]
    if hits:
        i, name = min(hits)
        return name, int(times[start+i]), last
    if deadline <= bell and last == deadline//NS*NS:
        return "TIMEOUT", int(deadline), last
    return "UNKNOWN", -1, last


def friction_state(efficiency, range60, range300, near):
    if not np.isfinite([efficiency, range60, range300, near]).all():
        return np.nan
    return int(efficiency <= .22 and range60 <= .60*range300 and near >= .5)


class PlaceHistory:
    """Index of B's witnessed interactions and publication times through each cut."""
    def __init__(self, seconds, zones):
        self.t = seconds.t.to_numpy()
        self.mid = (seconds.bid.to_numpy() + seconds.ask.to_numpy()) / 2
        self.seg = seconds.seg.to_numpy()
        self.publications = {b: z.sort_values("t", kind="stable") for b,z in zones.groupby("center")}
        self.cache = {}

    def describe(self, b, side, when):
        source = self.publications[b]
        pt = source.t.to_numpy()
        stop = pt.searchsorted(when, side="right")
        assert stop > 0
        if b not in self.cache:
            self.cache[b] = interactions(self.mid, self.seg, b, self.t.searchsorted(pt[0]))
        all_events = self.cache[b]
        through = self.t.searchsorted(when, side="right")-1
        flags = all_events[:all_events[:,1].searchsorted(through, side="right")]
        result = dict(x_b_pubs=stop, x_b_age_min=(when-pt[0])/(60*NS),
                      x_b_lastpub_min=(when-pt[stop-1])/(60*NS),
                      x_b_maxscale=source.sc.to_numpy()[:stop].max())
        for kind, tag in ((1, "break"), (-1, "reject")):
            events = flags[flags[:,3] == kind]
            prefix = "x_b_"+tag
            result[prefix+"_n"] = len(events)
            result[prefix+"_same_approach_n"] = int(np.sum(events[:,2] == side))
            if len(events):
                entry, resolved, approach, _ = events[-1]
                result[prefix+"_age_min"] = (when-self.t[resolved])/(60*NS)
                result[prefix+"_wait_sec"] = (self.t[resolved]-self.t[entry])/NS
                result[prefix+"_dir"] = side*approach*kind
                result[prefix+"_penetration"] = np.max((self.mid[entry:resolved+1]-b)*approach)
            else:
                for key in ("age_min","wait_sec","dir","penetration"):
                    result[prefix+"_"+key] = np.nan
        return result


def snapshot(s, t, segments, mid, grids, history, origin, when, i, b, c):
    side, group = origin.side, origin.seg
    price = mid[i]
    risk = origin.g_risk
    result = dict(x_dist_c=(c-.5*side-price)*side, x_dist_return=(price-b)*side+1.,
                  x_c_minus_b=(c-b)*side, x_risk=risk, x_side=side,
                  x_spread=s.ask.iat[i]-s.bid.iat[i], x_minutes_from_london=origin.g_hour*60
                  +(when-origin.decision_ns)/(60*NS),
                  x_prior_close_offset=origin.g_prior_close+(price-.5*(origin.bid+origin.ask))*side)
    for size in (60,300):
        w = mid[i-size+1:i+1]
        if len(w) != size or np.any(segments[i-size+1:i+1] != group):
            continue
        change = np.diff(w)
        distance = np.abs(change).sum()
        move = (w[-1]-w[0])*side
        rel = (w-b)*side
        result.update({f"x_range{size}":np.ptp(w), f"x_move{size}":move,
                       f"x_eff{size}":abs(move)/distance if distance>0 else 0.,
                       f"x_path{size}":distance, f"x_near{size}":np.mean(np.abs(rel)<=1.),
                       f"x_above{size}":np.mean(rel>.5),
                       f"x_cross{size}":np.count_nonzero(np.diff(np.sign(rel[rel!=0.])))})
    result["x_friction"] = friction_state(*(result.get(k,np.nan) for k in
                                              ("x_eff60","x_range60","x_range300","x_near60")))
    result["x_volume300"] = s.volume300.iat[i]
    result["x_volume_per_range300"] = s.volume300.iat[i] / max(.1,result.get("x_range300",np.nan))
    for key in (60,300,1800,"lon"):
        vw = s[f"vw{key}"]
        result[f"x_vwap_gap{key}"] = (price-vw.iat[i])*side
        result[f"x_vwap_sd{key}"] = s[f"sd{key}"].iat[i]
        result[f"x_vwap_slope{key}"] = ((vw.iat[i]-vw.iat[i-60])*side
                                         if i>=60 and segments[i-60]==group else np.nan)
    result.update({"x_"+k:v for k,v in renko_features(grids,when,group,side).items()})
    result.update(history.describe(b,side,when))
    return result


def day_bundle(day, previous, parents, cutoff=None):
    folder = CACHE/day
    s = pd.read_parquet(folder/"seconds.parquet")
    z = pd.read_parquet(folder/"zones.parquet")
    bricks = pd.read_parquet(folder/"bricks.parquet")
    if cutoff is not None:
        s, z, bricks = (f.loc[f.t <= cutoff] for f in (s,z,bricks))
    times = s.t.to_numpy()
    segments = s.seg.to_numpy()
    mid = (s.bid.to_numpy()+s.ask.to_numpy())/2
    seconds = s[["t","bid","ask","seg"]]
    if previous:
        prev = CACHE/previous
        history = pd.read_parquet(prev/"seconds.parquet",columns=list(seconds.columns))
        history["seg"] = np.where(history.seg>=0,history.seg+100_000_000,-1)
        seconds = pd.concat([history,seconds],ignore_index=True)
        z = pd.concat([pd.read_parquet(prev/"zones.parquet"),z],ignore_index=True)
    history = PlaceHistory(seconds,z)
    coarse = z[z.sc >= 200]
    grids = {sc:tuple(bricks.loc[bricks.sc==sc,k].to_numpy() for k in ("t","seg","di","batch")) for sc in SCALES}
    rows, episodes, coverage = [], [], []
    bell = clock(day,"17:00","America/New_York")
    for p in parents.itertuples(index=False):
        when, b, side = p.exit_ns, p.target_zone, p.side
        i = times.searchsorted(when,side="right")-1
        record = {k:getattr(p,k) for k in META}
        record.update(origin_ns=when,b_center=b,structural_r=p.g_risk,deadline_ns=when+HORIZON,
                      return_px=b-side,source_zone=p.zone,parent_count=p.parent_count)
        if i < 0 or when-times[i]>=NS or segments[i]!=p.seg:
            coverage.append(dict(record, admission="UNSUPPORTED_ORIGIN"))
            continue
        c = next_poi(coarse,when,side,b,mid[i])
        if not np.isfinite(c):
            coverage.append(dict(record,admission="NO_C"))
            continue
        record["c_center"] = c
        outcome, event, last = first_outcome(times,mid,segments,when,record["deadline_ns"],bell,p.seg,side,b,c)
        record.update(outcome=outcome,event_ns=event,support_end_ns=last)
        episodes.append(record)
        coverage.append(dict(record,admission="ADMITTED"))
        origin_x = {}
        for lag in LAGS:
            stamp = when + lag*60*NS
            # At an explicit prefix cut the held, most recent grid snapshot is already
            # available to a fractional-second decision between it and the next grid.
            prefix_contains_stamp = (cutoff is not None and stamp<=cutoff
                                     and last==stamp//NS*NS and stamp<=bell)
            if (lag and stamp>last and not prefix_contains_stamp) or (event>=0 and stamp>=event):
                break
            idx = times.searchsorted(stamp,side="right")-1
            assert segments[idx]==p.seg
            x = snapshot(s,times,segments,mid,grids,history,p,stamp,idx,b,c)
            if lag==0:
                origin_x = x
            delta = {"d_"+k[2:]:x[k]-origin_x.get(k,np.nan) for k in x if
                     k.startswith(("x_move","x_near","x_eff","x_dist_","x_vwap_gap","x_r50_",
                                   "x_b_break_n","x_b_reject_n","x_volume300","x_friction"))}
            rows.append(dict(record,checkpoint_ns=stamp,lag_min=lag,friction=x["x_friction"],**x,**delta))
    return rows,episodes,coverage


def feature_groups(columns):
    x = [k for k in columns if k.startswith("x_")]
    geometry = [k for k in x if k in ("x_dist_c","x_dist_return","x_c_minus_b","x_risk","x_side",
                                        "x_spread","x_minutes_from_london","x_prior_close_offset")]
    friction = [k for k in x if k.startswith(("x_eff","x_move","x_range","x_friction","x_cross",
                                               "x_path","x_above","x_near","x_volume"))]
    memory = [k for k in x if k.startswith("x_b_")]
    market = [k for k in x if k not in geometry+friction+memory]
    return dict(geometry=geometry,friction=friction,memory=memory,market=market,
                delta=[k for k in columns if k.startswith("d_")])


def unique_parents():
    source = pd.read_parquet(PARENTS,filters=[("exit_kind","=","target")])
    source["selected"] = source.joint_favorable | source.cal_joint_favorable
    source["episode_id"] = [f"{t}/{s}/{b:.1f}" for t,s,b in zip(source.exit_ns,source.side,source.target_zone)]
    source["parent_count"] = source.groupby(IDENTITY).origin_id.transform("count")
    # Selected historical portfolio has priority, otherwise use latest entry and ordinary risk on ties.
    ordered = source.sort_values(["selected","decision_ns","width"],ascending=[False,False,True])
    parents = ordered.drop_duplicates(IDENTITY)
    assert parents.selected.sum()==source.selected.sum() and parents.episode_id.is_unique
    return parents,source[["origin_id","episode_id","split","selected","width","decision_ns","entry_ns"]]


def run_day(args):
    return day_bundle(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    parents, links = unique_parents()
    sources = json.loads((CACHE.parent/"sources.json").read_text())
    previous = {d["date"]:d["previous"] for d in sources}
    groups = [(day,previous[day],g) for day,g in parents.groupby("date",sort=True)]
    tables = [[],[],[]]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(run_day,groups)):
            for dest, r in zip(tables, result):
                if r:
                    dest.append(pd.DataFrame(r))
            if (i+1)%25==0:
                print(f"Mapped {i+1}/{len(groups)} dates",flush=True)
    rows,eps,coverage = [pd.concat(parts,ignore_index=True) for parts in tables]
    assert not rows.duplicated(["episode_id","lag_min"]).any()
    assert set(rows.episode_id)==set(eps.episode_id) and coverage.episode_id.is_unique
    OUT.mkdir(parents=True,exist_ok=True)
    for name, frame in (("episodes",eps),("coverage",coverage),("parent_links",links),("checkpoints",rows)):
        frame.to_parquet(OUT/(name+".parquet"),index=False,compression="zstd")
    (OUT/"features.json").write_text(json.dumps(feature_groups(rows.columns),indent=2))
    coverage.groupby(["split","selected","admission"]).size().rename("n").to_csv(OUT/"admission.csv")
    rows.groupby(["split","selected","lag_min","friction","outcome"],dropna=False).size().rename("n").to_csv(OUT/"state_outcomes.csv")
    print(f"{len(coverage)} candidates, {len(eps)} admitted, {len(rows)} landmarks",flush=True)


if __name__=="__main__":
    main()
