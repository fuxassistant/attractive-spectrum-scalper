"""Native BBO first passage and path labels for paired hypothetical fills; no predictors."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT/"research_results"
OUT = LAB/"renko_passage_atlas"
SOURCE = LAB/"gc_session_trend_20261124/data/opportunities.parquet"
sys.path.insert(0, str(LAB/"gc_renko100_20261123/data"))
import build as archive

NS = 1_000_000_000
LATENCY = NS//10
LEVELS = (2, 4, 8, 12)
HORIZONS = (5, 15, 30)
SIDES = ("long", "short")


def quote_segments(day, rows, catalog):
    """Yield rows plus deduplicated native quote arrays for each continuous segment."""
    low, high = archive.session_hours.session_bounds_ns(day)
    for utc, group in rows.groupby("utc_date"):
        path = Path(catalog[utc][0]["market"])/"quotes.parquet"
        tab = pq.read_table(path, columns=archive.QCOL, use_threads=False,
                            filters=[("available_ns", ">=", low), ("available_ns", "<", high)])
        book = {key: tab[key].to_numpy() for key in archive.QCOL}
        unique = np.r_[np.diff(book["available_ns"]) != 0, True]
        book = {key: arr[unique] for key, arr in book.items()}
        spans = {book["available_ns"][a]: (a, b) for a, b in archive.runs(book)}
        for start, batch in group.groupby("segment_start"):
            a, b = spans[start]
            yield (batch, *(book[key][a:b] for key in ("available_ns", "bid_nano", "ask_nano")))


@njit(cache=True, nogil=True)
def one_side(clock, exit_side, entry, paid, sign):
    first = np.full(4, -1, np.int64)
    mae = np.full(4, np.nan)
    areas = np.full((3, 3), np.nan)
    cash = np.nan
    trigger = -1
    reason = -1
    fill = -1
    back = -1
    if entry < clock[0] or entry > clock[-1]:
        return first, mae, areas, back, trigger, fill, reason, cash
    i = np.searchsorted(clock, entry, side="right")-1
    now = entry
    high_loss = 0
    running_gain = 0.
    running_loss = 0.
    underwater = 0.
    for h in range(3):
        deadline = entry + HORIZONS[h]*60*NS
        until = min(deadline, clock[-1])
        while now <= until:
            mark = sign*(exit_side[i]-paid)
            high_loss = max(high_loss, -mark)
            for k in range(4):
                if first[k] < 0 and mark >= LEVELS[k]*NS:
                    first[k] = now
                    mae[k] = high_loss/NS
            if first[0] >= 0 and back < 0 and mark <= 0:
                back = now
            if trigger < 0 and (mark >= 8*NS or mark <= -4*NS):
                trigger = now
                reason = 1 if mark >= 8*NS else -1
            if now == until:
                break
            next_quote = clock[i+1] if i+1 < len(clock) else until
            boundary = min(until, next_quote)
            seconds = (boundary-now)/NS
            running_gain += max(mark/NS, 0.)*seconds
            running_loss += max(-mark/NS, 0.)*seconds
            underwater += seconds*(mark < 0)
            now = boundary
            if now == next_quote:
                i += 1
        if deadline <= clock[-1]:
            areas[h, 0] = running_gain
            areas[h, 1] = running_loss
            areas[h, 2] = underwater
        if h == 1 and trigger < 0 and deadline <= clock[-1]:
            trigger = deadline
            reason = 0
        if deadline >= clock[-1]:
            break
    if trigger >= 0 and trigger+LATENCY <= clock[-1]:
        fill = trigger+LATENCY
        cash = sign*(exit_side[np.searchsorted(clock, fill, side="right")-1]-paid)/NS
    return first, mae, areas, back, trigger, fill, reason, cash


def reference(clock, book, entry, paid, sign):
    """Independent vector first-hit indices, integrals over intervals and trade execution."""
    start = clock.searchsorted(entry, side="right")-1
    if not (clock[0] <= entry <= clock[-1]):
        return None
    stop = min(len(clock),clock.searchsorted(entry+1800*NS+LATENCY,side="left")+1)
    times = np.r_[entry, clock[start+1:stop]]
    mark = sign*(book[start:stop].astype(np.int64)-paid)
    def first(test, limit):
        ix = np.flatnonzero(test & (times <= entry + limit*60*NS))
        return (int(times[ix[0]]), max(0., -mark[:ix[0]+1].min()/NS)) if len(ix) else (-1, np.nan)
    hits = [first(mark >= v*NS, 30) for v in LEVELS]
    back = first((times >= hits[0][0]) & (mark <= 0),30)[0] if hits[0][0]>=0 else -1
    take = first(mark >= 8*NS,15)[0]
    stop = first(mark <= -4*NS,15)[0]
    deadlines = [(t,r) for t,r in [(take,1),(stop,-1),(entry+900*NS,0)] if 0<=t<=times[-1]]
    trigger, reason = min(deadlines,key=lambda x:x[0]) if deadlines else (-1,-1)
    fill = trigger+LATENCY if 0<=trigger<=times[-1]-LATENCY else -1
    cash = mark[times.searchsorted(fill,side="right")-1]/NS if fill>=0 else np.nan
    areas = []
    for horizon in HORIZONS:
        end = entry+horizon*60*NS
        if end>times[-1]:
            areas.append([np.nan]*3)
            continue
        subset = times < end
        seconds = np.diff(np.r_[times[subset],end])/NS
        area_mark = mark[subset]/NS
        areas.append([seconds@area_mark.clip(0), seconds@(-area_mark).clip(0), seconds@(area_mark<0)])
    return np.array([r[0] for r in hits],dtype=np.int64), np.array([r[1] for r in hits]), areas, back, trigger, fill, reason, cash


def side_fields(side):
    return ([f"{side}_hit{v}_ns" for v in LEVELS] + [f"{side}_mae{v}" for v in LEVELS] +
            [f"{side}_{stat}_{h}" for h in HORIZONS for stat in ["positive_area","negative_area","underwater_s"]] +
            [f"{side}_back_from2_ns",f"{side}_trigger_ns",f"{side}_exit_ns",f"{side}_reason",f"{side}_cash"])


def day_rows(chunk,catalog):
    day, rows = chunk
    out = []
    checks = 0
    for batch, clock, bid, ask in quote_segments(day, rows, catalog):
        changes = np.r_[True, (np.diff(bid)!=0)|(np.diff(ask)!=0)]
        changes[-1] = True
        t, b, a = clock[changes], bid[changes], ask[changes]
        for row in batch.itertuples():
            entry = int(row.entry_ns)
            known = t[0] <= entry <= t[-1]
            index = t.searchsorted(entry,side="right")-1
            result = [row.origin_id,entry,t[-1],bool(known),b[index]/NS if known else np.nan,a[index]/NS if known else np.nan]
            for sign,book,raw_book,paid in [(1,b,bid,a[index]),(-1,a,ask,b[index])]:
                values = one_side(t, book, entry, paid, sign)
                if row.origin_id%113 == 0 and known:
                    check = reference(clock,raw_book,entry,paid,sign)
                    np.testing.assert_array_equal(values[0],check[0].astype(np.int64))
                    assert values[3:7] == check[3:7]
                    for u,v in [(values[1],check[1]),(values[2],check[2]),(values[7],check[7])]:
                        np.testing.assert_allclose(u,v,rtol=1e-11,atol=1e-9,equal_nan=True)
                    checks += 1
                if row.exit_ns >= 0:
                    j=t.searchsorted(row.exit_ns,side="right")-1
                    assert abs(sign*(book[j]-paid)/NS - (row.long if sign==1 else row.short)) < 1e-7
                first, adverse, areas, back, trigger, fill, reason, cash = values
                result.extend([*first,*adverse,*areas.ravel(),back,trigger,fill,reason,cash])
            out.append(result)
    return out, checks


def categories(data):
    labels = {}
    for level in LEVELS:
        long = data[f"long_hit{level}_ns"]
        short = data[f"short_hit{level}_ns"]
        for h in HORIZONS:
            end = data.entry_ns + h*60*NS
            full = data.entry_known & data.support_end_ns.ge(end)
            l = long.ge(0) & long.le(end)
            s = short.ge(0) & short.le(end)
            for side, hit in [("long", l), ("short", s)]:
                labels[f"{side}_state{level}_{h}"] = pd.Categorical(np.select([hit,full],["HIT","MISS"],"UNKNOWN"))
            labels[f"race{level}_{h}"] = pd.Categorical(np.select([l & (~s | long.lt(short)),
                     s & (~l | short.lt(long)),l & s,full],["LONG","SHORT","TIE","NONE"],"UNKNOWN"))
    return pd.concat([data,pd.DataFrame(labels,index=data.index)],axis=1)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frame = pd.read_parquet(SOURCE)
    starts = frame[frame.fixed_slot].sort_values("origin_id")
    assert len(starts)==48203 and (starts.entry_ns-starts.signal_ns==LATENCY).all()
    catalog = archive.replay.source_catalog()
    records, checks = [], 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(found,count) in enumerate(pool.map(lambda item:day_rows(item,catalog),starts.groupby("date"))):
            records.extend(found)
            checks += count
            if i%50 == 0: print("sessions",i+1,"origins",len(records),flush=True)
    columns = ["origin_id","entry_ns","support_end_ns","entry_known","entry_bid","entry_ask",*side_fields("long"),*side_fields("short")]
    data = pd.DataFrame(records, columns=columns).sort_values("origin_id").reset_index(drop=True)
    np.testing.assert_array_equal(data.origin_id, starts.origin_id)
    for side in SIDES:
        for v in LEVELS:
            hit = data[f"{side}_hit{v}_ns"]
            assert ((hit < 0) | (data.entry_known & hit.ge(data.entry_ns) & hit.le(data.support_end_ns))).all()
        assert data[f"{side}_cash"].notna().equals(data[f"{side}_exit_ns"].ge(0))
    result = categories(data)
    tmp=OUT/"paths.build.parquet"
    result.to_parquet(tmp,index=False)
    target=OUT/"paths.parquet"
    tmp.replace(target)
    (OUT/"path_receipt.json").write_text(json.dumps(dict(rows=len(result), days=int(starts.date.nunique()),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),paths_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        independent_raw_side_paths=checks, known_entries=int(data.entry_known.sum()), initial_latency_ns=LATENCY,
        exit_latency_ns=LATENCY,extra_commission=0,levels=LEVELS,horizons=HORIZONS),indent=2))
    print("published",len(result),"verified native sides",checks,flush=True)


if __name__ == "__main__":
    main()
