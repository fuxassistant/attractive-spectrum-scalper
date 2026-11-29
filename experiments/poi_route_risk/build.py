"""Freeze the current zone, invalidation and next mapped POI in each available direction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd

from .memory import ZoneMap
from .opening import session_contest
from .paths import trace, HORIZONS
from .prepare import NS,SCALES,CACHE,OUT,catalog,clock,quotes


def renko_features(grids,now,seg,side):
    x = {}
    for sc,(times,segments,directions,batches) in grids.items():
        end = times.searchsorted(now,side="right")
        pref = f"r{sc}_"
        x[pref+"count15"] = 0
        if not end or segments[end-1]!=seg:
            continue
        start = max(times.searchsorted(now-900*NS,side="right"),segments.searchsorted(seg))
        j = max(end-8,segments.searchsorted(seg))
        dirs,qty = directions[j:end],batches[j:end]
        x.update({pref+"count15":end-start,pref+"idle":(now-times[end-1])/NS,
                  pref+"direction":directions[end-1]*side,pref+"trend8":np.average(dirs,weights=qty)*side,
                  pref+"pace8":(times[end-1]-times[j])/NS/max(1,end-1-j),
                  pref+"turn15":np.count_nonzero(np.diff(directions[start:end]))})
    return x


def observations(r,until_ns=None,*,cache=None,previous_cache=None):
    day = r["date"]
    cache = CACHE if cache is None else cache
    folder = cache/day
    s = pd.read_parquet(folder/"seconds.parquet")
    z = pd.read_parquet(folder/"zones.parquet")
    bricks = pd.read_parquet(folder/"bricks.parquet")
    opens = [] if until_ns is not None else [dict(session_contest(s,day,*venue),symbol=r["symbol"],prior_date=r["previous"])
             for venue in (("London","Europe/London","08:00"),("NewYork","America/New_York","09:30"))]
    if until_ns is not None:
        s,z,bricks = (table[table.t<=until_ns] for table in (s,z,bricks))
    cols = ["t","bid","ask","seg"]
    history_s = s[cols]
    offset = 0
    prior_close = np.nan
    if r["previous"]:
        prev = (cache if previous_cache is None else previous_cache)/r["previous"]
        old = pd.read_parquet(prev/"seconds.parquet",columns=cols)
        prior_close = (old.bid.iat[-1]+old.ask.iat[-1])/2
        old["seg"] = np.where(old.seg>=0,old.seg+100_000_000,-1)
        history_s = pd.concat([old,history_s],ignore_index=True)
        z = pd.concat([pd.read_parquet(prev/"zones.parquet"),z],ignore_index=True)
        offset = len(old)
    book = ZoneMap(history_s,z)
    grids = {sc:tuple(bricks.loc[bricks.sc==sc,c].to_numpy() for c in ("t","seg","di","batch"))
             for sc in SCALES}
    times,seg = s.t.to_numpy(),s.seg.to_numpy()
    mid = (s.bid.to_numpy()+s.ask.to_numpy())/2
    london = clock(day,"08:00","Europe/London")
    cutoff = clock(day,"15:30","America/New_York")
    slots = np.flatnonzero(s.entry.to_numpy() & (times%(900*NS)==0)&(times<cutoff))
    records = []
    counts = dict(date=day,slots=len(slots),supported=0,source=0,both_routes=0)
    for i in slots:
        if i<3600 or seg[i]<0 or seg[i]!=seg[i-3600]:
            continue
        counts["supported"] += 1
        now = times[i]
        book.advance(now)
        price = mid[i]
        w = np.ptp(mid[i-3600:i+1])
        zone,targets = book.locations(price,max(4.,.5*w))
        if zone is None:
            continue
        counts["source"] += 1
        counts["both_routes"] += int(len(targets)==2)
        source = book.snapshot(zone,i+offset)
        range30 = np.ptp(mid[i-1800:i+1])
        for side,target in targets.items():
            ref = s.ask.iat[i] if side==1 else s.bid.iat[i]
            take = target-side*.5
            stop = zone-side*(.5+max(.5,.12*range30))
            risk = (ref-stop)*side
            if risk<=0 or (take-ref)*side<=0:
                continue
            dst = book.snapshot(target,i+offset)
            row = dict(date=day,symbol=r["symbol"],decision_ns=now,seg=seg[i],side=side,
                       bid=s.bid.iat[i],ask=s.ask.iat[i],zone=zone,target_zone=target,
                       take=take,stop=stop,wide_stop=stop-side*risk,
                       g_risk=risk,g_reward=(take-ref)*side,g_rr=(take-ref)*side/risk,
                       g_source_offset=(price-zone)*side,g_hour=(now-london)/(3600*NS),
                       g_spread=s.ask.iat[i]-s.bid.iat[i],g_side=side,g_range60=w,g_range30=range30,
                       g_range5=np.ptp(mid[i-300:i+1]),g_trend60=(price-mid[i-3600])*side,
                       g_trend5=(price-mid[i-300])*side,g_prior_close=(price-prior_close)*side)
            row.update(renko_features(grids,now,seg[i],side))
            row["v_volume300"] = s.volume300.iat[i]
            for scale in (60,300,1800,"lon"):
                vw = s[f"vw{scale}"]
                row[f"v_gap{scale}"] = (price-vw.iat[i])*side
                row[f"v_sigma{scale}"] = s[f"sd{scale}"].iat[i]
                row[f"v_slope{scale}"] = (vw.iat[i]-vw.iat[i-300])*side
            for name,features in (("src",source),("dst",dst)):
                for k,v in features.items():
                    row[f"{name}_{k}"] = v*side if k.endswith("_side") else v
            records.append(row)
    return records,opens,counts


def build_day(r):
    records,opens,counts = observations(r)
    t,b,a,group,_ = quotes(r)
    boundaries = np.r_[0,np.flatnonzero(np.diff(group)!=0)+1,len(t)]
    lookup = {group[l]:(l,e) for l,e in zip(boundaries[:-1],boundaries[1:]) if group[l]>=0}
    frame = pd.DataFrame(records)
    labels = []
    for seg,rows in frame.groupby("seg") if len(frame) else []:
        l,e = lookup[seg]
        tt,bb,aa = t[l:e],b[l:e]/NS,a[l:e]/NS
        changes = np.r_[0,np.flatnonzero((bb[1:]!=bb[:-1])|(aa[1:]!=aa[:-1]))+1]
        for row in rows.itertuples():
            j = tt.searchsorted(row.decision_ns,side="right")-1
            assert j>=0 and bb[j]==row.bid and aa[j]==row.ask
            for horizon in HORIZONS:
                outcome = trace(tt,bb,aa,row.decision_ns,row.side,row.take,row.stop,row.wide_stop,horizon,changes)
                labels.append(dict(decision_ns=row.decision_ns,side=row.side,h=horizon//60,**outcome))
    folder = CACHE/r["date"]
    for name,items in (("routes",records),("paths",labels),("opening",opens)):
        pd.DataFrame(items).to_parquet(folder/(name+".parquet"),index=False)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--dates",nargs="*")
    args = parser.parse_args()
    days = [r for r in catalog() if not args.dates or r["date"] in args.dates]
    counts = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i,record in enumerate(pool.map(build_day,days)):
            counts.append(record)
            if i%25==0:
                print(f"Replayed {i+1}/{len(days)}",flush=True)
    if not args.dates:
        pd.DataFrame(counts).to_csv(OUT/"admission.csv",index=False)
        for name in ("routes","paths","opening"):
            tables = [pd.read_parquet(CACHE/r["date"]/(name+".parquet")) for r in days]
            pd.concat(tables,ignore_index=True).to_parquet(OUT/(name+".parquet"),index=False)
        (OUT/"contract.json").write_text(json.dumps(dict(scales=SCALES,horizons_minutes=[h//60 for h in HORIZONS],
            trade_fee=0,entry_latency_ms=100,exit_trigger_latency_ms=100,size=1,train_before="2026-04-01",
            calibration_before="2026-06-01",opening_pair="previous weekday, same contract and venue"),indent=2))


if __name__=="__main__":
    main()
