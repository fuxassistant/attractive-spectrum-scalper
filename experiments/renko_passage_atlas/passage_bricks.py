"""Independent elapsed Renko clocks from hypothetical entry to each side's first +4/+8/+12."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from map_build import SCALES, NS, BASE, OUT, archive, _crossings

DEST = OUT / "clock"
SIDES = ("long","short")
GOALS = (4,8,12)
UNITS = ("packets","bodies","reversals")


def process_day(day, origins, catalog, event_groups):
    lo, hi = archive.session_hours.session_bounds_ns(day)
    zero, batches = {}, []
    tested = 0
    for stamp in pd.date_range(pd.Timestamp(lo,tz="UTC").normalize(),pd.Timestamp(hi-1,tz="UTC").normalize()):
        utc = str(stamp.date())
        if utc not in catalog:
            continue
        record = catalog[utc][0]
        symbol = record["entry"]["selection"]["symbol"]
        tab = pq.read_table(Path(record["market"])/"quotes.parquet",columns=archive.QCOL,use_threads=False,
                            filters=[("available_ns",">=",lo),("available_ns","<",hi)])
        q = {k:tab[k].to_numpy() for k in tab.column_names}
        if not len(q["available_ns"]):
            continue
        unique = np.r_[np.diff(q["available_ns"])!=0,True]
        q = {k:v[unique] for k,v in q.items()}
        for left,right in archive.runs(q):
            t = q["available_ns"][left:right]
            mid = (q["bid_nano"][left:right]+q["ask_nano"][left:right])//2
            first = zero.setdefault(symbol,int(mid[0]))
            group = origins[(origins.segment_start==t[0]) & origins.symbol.eq(symbol)]
            if not len(group):
                continue
            entry = group.entry_ns.to_numpy()
            output = {k:group[k].to_numpy() for k in ["origin_id","scale","entry_ns"]}
            for scale in SCALES:
                aligned = np.flatnonzero((mid-first)%(scale*NS)==0)
                if len(aligned):
                    anchor = int(aligned[0])
                    packets = np.asarray(_crossings(mid[anchor:], scale*NS, 2),dtype=np.int64)[:-1]
                    assert np.all(packets[:,5]>0)
                    ts = t[anchor+packets[:,0]]
                    assert np.all(np.diff(ts)>0)
                    flips = packets[:,3]*packets[:,4] == -1
                    expected = event_groups.get((str(day),symbol,int(t[0]),scale),np.empty(0,dtype=np.int64))
                    np.testing.assert_array_equal(ts[flips], expected)
                    own = group.scale.to_numpy()==scale
                    pos=ts.searchsorted(group.signal_ns.to_numpy()[own])
                    np.testing.assert_array_equal(ts[pos],group.signal_ns.to_numpy()[own])
                    np.testing.assert_array_equal(packets[pos,3],group.side.to_numpy()[own])
                    seed_t = int(t[anchor])
                    cum_bodies = np.r_[0,packets[:,5].cumsum()]
                    cum_flips = np.r_[0,flips.cumsum()]
                else:
                    seed_t = np.iinfo(np.int64).max
                    ts=np.empty(0,dtype=np.int64)
                    cum_bodies=cum_flips=np.array([0],dtype=np.int64)
                    assert not group.scale.eq(scale).any()
                begin = ts.searchsorted(entry,"right")
                for side in SIDES:
                    for level in GOALS:
                        stop = group[f"{side}_hit{level}_ns"].to_numpy()
                        ok=(stop>=entry) & (entry>=seed_t)
                        assert np.all(stop[ok]<=t[-1])
                        end=ts.searchsorted(stop,"right")
                        arrays=(end-begin, cum_bodies[end]-cum_bodies[begin],cum_flips[end]-cum_flips[begin])
                        for unit, values in zip(UNITS,arrays):
                            assert np.all(values[ok]>=0)
                            output[f"{side}{level}_s{scale}_{unit}"]=np.where(ok,values,-1).astype("int32")
                        assert np.all(arrays[1][ok]>=arrays[0][ok])
                        assert np.all(arrays[0][ok]>=arrays[2][ok])
                        if ok.any():
                            sample=np.flatnonzero(ok)[np.count_nonzero(ok)//2]
                            interval=(ts>entry[sample]) & (ts<=stop[sample])
                            np.testing.assert_array_equal([a[sample] for a in arrays],
                                [interval.sum(), packets[interval,5].sum(), flips[interval].sum()])
                            tested+=1
            batches.append(pd.DataFrame(output))
    return batches,tested


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    raw=pd.read_parquet(BASE/"opportunities.parquet")
    d=raw.loc[raw.fixed_slot,["origin_id","date","symbol","scale","signal_ns","segment_start","side"]]
    cols=["origin_id","entry_ns"]+[f"{side}_hit{level}_ns" for side in SIDES for level in GOALS]
    d=d.merge(pd.read_parquet(OUT/"paths.parquet",columns=cols),validate="one_to_one",on="origin_id")
    events=pd.read_parquet(OUT/"map_events.parquet",columns=["date","symbol","segment_start","scale","available_ns"])
    mapping={k:v.available_ns.to_numpy() for k,v in events.groupby(["date","symbol","segment_start","scale"])}
    catalog=archive.replay.source_catalog()
    frames,checks=[],0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for frames_day,n in pool.map(lambda kv:process_day(kv[0],kv[1],catalog,mapping),d.groupby("date")):
            frames.extend(frames_day);checks+=n
    clock=pd.concat(frames,ignore_index=True).sort_values("origin_id")
    np.testing.assert_array_equal(clock.origin_id,d.origin_id.sort_values())
    for col in clock.columns[3:]:
        clock[col]=clock[col].mask(clock[col]<0).astype("Int32")
    clock.to_parquet(DEST/"arrival.parquet",index=False)
    sources=OUT.parent/"gc_weekly_sequence_20261124/evaluation/ledger.parquet"
    oot=pd.read_parquet(sources,columns=["origin_id"])
    labels=d.merge(oot,on="origin_id",validate="one_to_one").merge(clock.drop(columns=["scale","entry_ns"]),on="origin_id",validate="one_to_one")
    assert len(labels)==44200
    rows=[]
    for goal in GOALS:
        for side in SIDES:
            time_col=f"{side}_hit{goal}_ns"
            for step in SCALES:
                for cohort, subset in [("all",labels),("own",labels[labels.scale==step])]:
                    if not len(subset):continue
                    hit=subset[subset[time_col]>=0].copy()
                    cols=[f"{side}{goal}_s{step}_{metric}" for metric in UNITS]
                    measurable=hit.dropna(subset=cols)
                    row=dict(goal=goal,side=side,renko_step=step,cohort=cohort,offered=len(subset),
                             hits=len(hit),clock_known=len(measurable),no_anchor_before_entry=len(hit)-len(measurable))
                    row["median_seconds"]=float((measurable[time_col]-measurable.entry_ns).median()/NS)
                    for unit,name in zip(UNITS,cols):
                        row.update({f"{unit}_p{q}":float(measurable[name].quantile(q/100)) for q in [25,50,75]})
                    rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv(DEST/"summary.csv",index=False)
    receipt=dict(rows=len(d),oot=len(labels),direct_span_counts=checks,exact_signal_checks=len(d),scales=list(SCALES),
                 all_segment_reversal_clocks_match_map=True,units=list(UNITS),targets=list(GOALS),source_hashes={
                 name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in ["paths.parquet","map_events.parquet"]},
                 sha256=hashlib.sha256((DEST/"arrival.parquet").read_bytes()).hexdigest())
    (DEST/"receipt.json").write_text(json.dumps(receipt,indent=2))
    print(summary[(summary.goal==8)&summary.cohort.eq("own")].to_string(index=False))


if __name__=="__main__":
    main()
