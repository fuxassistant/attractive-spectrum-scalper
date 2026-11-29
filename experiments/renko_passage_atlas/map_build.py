"""Multi-scale reversal levels. A geometric pivot becomes a public level at its confirming quote."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_results/renko_passage_atlas"
BASE = ROOT / "research_results/gc_session_trend_20261124/data"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research_results/gc_renko100_20261123/data"))
import build as archive
from spectrum.features.renko import _crossings

NS = 10**9
SCALES = (1, 2, 5, 10)
TURN_GEOMETRY = ["prior_bricks", "prior_net", "prior_efficiency", "net_before_last_print",
                 "last_print_net", "confirm_batch", "confirm_net", "prior_single"]
TURN_TIME = ["prior_seconds", "last_print_seconds", "confirm_seconds", "confirm_delay_from_extreme"]


def structure(t, mid, zero, step):
    aligned = np.flatnonzero((mid-zero) % (step*NS) == 0)
    if not len(aligned):
        return None, pd.DataFrame()
    anchor = aligned[0]
    bricks = np.asarray(_crossings(mid[anchor:], step*NS, 2), dtype="int64")[:-1]
    if not len(bricks):
        return None, pd.DataFrame()
    idx = anchor + bricks[:, 0]
    flip = np.r_[True, np.diff(bricks[:, 3]) != 0]
    starts = np.flatnonzero(flip)
    first = np.maximum.accumulate(np.where(flip, np.arange(len(idx)), 0))
    total = np.r_[0, np.cumsum(bricks[:, 5])]
    count = total[1:] - total[first]
    clock = t[idx]
    run = (clock, bricks[:, 3], count, clock[first])
    if len(starts) < 2:
        return run, pd.DataFrame()
    old, new = starts[:-1], starts[1:]
    pivot_idx = idx[new-1]
    old_start = np.where(old > 0, idx[np.maximum(0, old-1)], anchor)
    before_last = np.where(new-1 > old, idx[np.maximum(new-2, 0)], old_start)
    confirm = idx[new]
    old_side = bricks[old, 3]
    # Real BBO midpoint travel versus chart levels. A tie in extreme price chooses its last publication.
    ext_idx = []
    for left, right, sign in zip(old_start, confirm, old_side):
        backwards = mid[left:right][::-1]
        offset = np.argmax(backwards) if sign == 1 else np.argmin(backwards)
        ext_idx.append(right-1-offset)
    ext_idx = np.array(ext_idx)
    travel = np.r_[0, np.cumsum(np.abs(np.diff(mid)))]
    path = (travel[pivot_idx]-travel[old_start])/NS
    net = old_side * (mid[pivot_idx]-mid[old_start])/NS
    events = pd.DataFrame(dict(
        available_ns=t[confirm], pivot_ns=t[pivot_idx], level=bricks[new-1, 2]/NS,
        actual_extreme_ns=t[ext_idx], actual_extreme=mid[ext_idx]/NS,
        direction=bricks[new, 3], prior_bricks=count[new-1], prior_net=net,
        prior_efficiency=np.divide(np.abs(net),path,out=np.full_like(net,np.nan),where=path>0),
        prior_seconds=(t[pivot_idx]-t[old_start])/NS,
        last_print_seconds=(t[pivot_idx]-t[before_last])/NS,
        net_before_last_print=old_side*(mid[before_last]-mid[old_start])/NS,
        last_print_net=old_side*(mid[pivot_idx]-mid[before_last])/NS,
        confirm_batch=bricks[new,5], confirm_net=bricks[new,3]*(mid[confirm]-mid[pivot_idx])/NS,
        confirm_seconds=(t[confirm]-t[pivot_idx])/NS, scale=step,
        prior_single=(count[new-1]==1).astype(int),
        confirm_delay_from_extreme=(t[confirm]-t[ext_idx])/NS))
    return run, events


def current_features(group, runs, tables):
    clock = group.signal_ns.to_numpy()
    frame = group[["origin_id", "date", "symbol", "signal_ns", "mid"]].copy()
    for scale, run in zip(SCALES, runs):
        d = np.full((len(group), 3),np.nan)
        if run is not None:
            ts, side, bodies, start = run
            pos = ts.searchsorted(clock, "right")-1
            keep = pos >= 0
            d[keep,0] = side[pos[keep]]
            d[keep,1] = bodies[pos[keep]]
            d[keep,2] = (clock[keep]-start[pos[keep]])/NS
            own = group.scale.to_numpy() == scale
            assert keep[own].all()
            if not np.array_equal(ts[pos[own]], clock[own]):
                wrong = group.loc[own, ["date","utc_date","symbol","signal_ns","segment_start","scale"]].iloc[
                    np.flatnonzero(ts[pos[own]] != clock[own])[:3]]
                raise ValueError(f"Renko publication mismatch: {wrong.to_dict('records')}")
            np.testing.assert_array_equal(side[pos[own]], group.side.to_numpy()[own])
        names = [f"turn_s{scale}_direction",f"turn_s{scale}_bodies",f"turn_s{scale}_age_s"]
        frame[names] = d
    names = TURN_GEOMETRY + TURN_TIME
    frame[names] = np.nan
    for step, events in zip(SCALES,tables):
        own = group.scale.eq(step)
        if not own.any():
            continue
        pos = events.available_ns.to_numpy().searchsorted(clock[own], "right")-1
        assert (pos>=0).all()
        frame.loc[own,names] = events[names].to_numpy()[pos]
        np.testing.assert_array_equal(events.prior_bricks.to_numpy()[pos], group.x_previous_run.to_numpy()[own])
    return frame


def day_data(day, origins, catalog, organizer_zero=None):
    lo, hi = archive.session_hours.session_bounds_ns(day)
    zero = dict(organizer_zero or {})
    rows, levels, cuts = [], [], 0
    for stamp in pd.date_range(pd.Timestamp(lo,tz="UTC").normalize(),pd.Timestamp(hi-1,tz="UTC").normalize()):
        utc = str(stamp.date())
        if utc not in catalog:
            continue
        rec = catalog[utc][0]
        symbol = rec["entry"]["selection"]["symbol"]
        f = pq.read_table(Path(rec["market"])/"quotes.parquet",columns=archive.QCOL,
                          filters=[("available_ns",">=",lo),("available_ns","<",hi)],use_threads=False)
        q = {c:f[c].to_numpy() for c in archive.QCOL}
        if not len(q["available_ns"]):
            continue
        unique = np.r_[np.diff(q["available_ns"])!=0,True]
        q = {k:v[unique] for k,v in q.items()}
        for a,b in archive.runs(q):
            t = q["available_ns"][a:b]
            mid = (q["bid_nano"][a:b]+q["ask_nano"][a:b])//2
            first_price = zero.setdefault(symbol,mid[0])
            # Preserve the last timestamp but allow no fabricated interpolated brick publications.
            seg = t[0]
            group = origins[origins.segment_start.eq(seg) & origins.symbol.eq(symbol)]
            # Keep unchanged midpoint rows to reproduce the last-extreme publication time.
            runs,tables=[],[]
            for scale in SCALES:
                run, events = structure(t,mid,first_price,scale)
                runs.append(run)
                tables.append(events)
                if len(events):
                    levels.append(events.assign(date=day,symbol=symbol,segment_start=seg))
            if len(group):
                local = current_features(group,runs,tables)
                if cuts == 0:
                    chosen = group.iloc[[len(group)//2]]
                    end = t.searchsorted(chosen.signal_ns.iat[0],"right")
                    smaller = [structure(t[:end],mid[:end],first_price,s) for s in SCALES]
                    check = current_features(chosen,[x[0] for x in smaller],[x[1] for x in smaller])
                    pd.testing.assert_frame_equal(local.loc[chosen.index],check)
                    for i,(_,events) in enumerate(smaller):
                        expected=tables[i]
                        if len(expected):
                            expected=expected[expected.available_ns<=chosen.signal_ns.iat[0]]
                        if len(expected) or len(events):
                            pd.testing.assert_frame_equal(expected.reset_index(drop=True),events.reset_index(drop=True))
                    cuts += 1
                rows.append(local)
    return rows, levels, cuts


def freeze_map(frame, levels):
    # Levels are event records, including repeated prices and separate scale confirmations.
    n = len(frame)
    features = {f"poi_{side}_{field}":np.full(n,np.nan)
                for side in ["up","down"]
                for field in ["level","distance","scales","events","age_s","direction","inside8_scales","inside8_events"]}
    features["poi_within1_scales"] = np.zeros(n)
    features["poi_within1_events"] = np.zeros(n)
    features["poi_exact_events"] = np.zeros(n)
    if levels.empty:
        return pd.DataFrame(features,index=frame.index)
    ordered = levels.sort_values("available_ns",kind="stable")
    clock, price, scales, directions = (ordered[c].to_numpy() for c in ["available_ns","level","scale","direction"])
    for i,(now,mid) in enumerate(zip(frame.signal_ns,frame.mid)):
        end=clock.searchsorted(now,"right")
        if not end:
            continue
        dist = price[:end]-mid
        nearby=np.abs(dist)<=1.0000001
        features["poi_within1_scales"][i]=len(np.unique(scales[:end][nearby]))
        features["poi_within1_events"][i]=nearby.sum()
        features["poi_exact_events"][i]=np.count_nonzero(np.abs(dist)<1e-8)
        for name,sign in [("up",1),("down",-1)]:
            delta=sign*dist
            eligible=delta>1e-8
            inside=eligible & (delta<=8.0000001)
            features[f"poi_{name}_inside8_scales"][i]=len(np.unique(scales[:end][inside]))
            features[f"poi_{name}_inside8_events"][i]=inside.sum()
            if not eligible.any():
                continue
            near=delta[eligible].min()
            exact=np.flatnonzero(np.abs(delta-near)<1e-8)
            last=exact[-1]
            band=np.abs(delta-near)<=1.0000001
            for field, value in [("level",price[last]),("distance",near),
                                 ("scales",len(np.unique(scales[:end][band]))),("events",band.sum()),
                                 ("age_s",(now-clock[last])/NS),("direction",directions[last])]:
                features[f"poi_{name}_{field}"][i]=value
    return pd.DataFrame(features,index=frame.index)


def write(df, name):
    path=OUT/name
    temp=path.with_suffix(".partial")
    df.to_parquet(temp,index=False)
    temp.replace(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=BASE/"opportunities.parquet"
    origins=pd.read_parquet(source)
    origins=origins[origins.fixed_slot].copy()
    catalog=archive.replay.source_catalog()
    days=sorted(pd.read_csv(BASE/"sessions.csv").date.unique())
    rows,levels,cuts=[],[],0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(f,e,n) in enumerate(pool.map(lambda day:day_data(day,origins[origins.date.eq(day)],catalog),days)):
            rows.extend(f)
            levels.extend(e)
            cuts+=n
            if (i+1) % 25 == 0:
                print(f"{i+1}/{len(days)} sessions replayed",flush=True)
    frame=pd.concat(rows,ignore_index=True).sort_values("origin_id").reset_index(drop=True)
    events=pd.concat(levels,ignore_index=True).sort_values(["date","available_ns","scale"]).reset_index(drop=True)
    assert (events.pivot_ns<events.available_ns).all()
    assert (events.actual_extreme_ns<events.available_ns).all()
    assert len(frame)==48203 and frame.origin_id.is_unique
    groups={}
    groups["reversal"]=[f"turn_s{s}_{k}" for s in SCALES for k in ["direction","bodies"]]+TURN_GEOMETRY
    groups["timing"]=[f"turn_s{s}_age_s" for s in SCALES]+TURN_TIME
    maps=[]; verified=0
    by_date={k:v for k,v in events.groupby(["date","symbol"])}
    for (day,symbol),block in frame.groupby(["date","symbol"]):
        previous=str((pd.Timestamp(day)-pd.offsets.BDay(1)).date())
        bank=pd.concat([by_date[k] for k in [(previous,symbol),(day,symbol)] if k in by_date],ignore_index=True)
        part=freeze_map(block,bank)
        chosen=block.iloc[[len(block)//2]]
        cut=chosen.signal_ns.iat[0]
        pd.testing.assert_frame_equal(part.loc[chosen.index],freeze_map(chosen,bank[bank.available_ns<=cut]))
        verified+=1
        maps.append(part)
    maps=pd.concat(maps).sort_index()
    groups["map"]=[c for c in maps if not c.endswith("_level")]
    frame=pd.concat([frame,maps],axis=1)
    write(events,"map_events.parquet")
    (OUT/"map_groups.json").write_text(json.dumps(groups,indent=2))
    write(frame,"map_features.parquet")
    receipt=dict(rows=len(frame),events=len(events),dates=frame.date.nunique(),prefix_cuts=cuts,
                 bank_cut_checks=verified,scales=SCALES,per_scale=events.groupby("scale").size().to_dict(),
                 groups={k:len(v) for k,v in groups.items()},
                 parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (OUT/"map_receipt.json").write_text(json.dumps(receipt,indent=2))
    print(receipt,flush=True)


if __name__=="__main__":
    main()
