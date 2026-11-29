"""Five native Renko clocks as-of each of eight successive decision-time packets."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(RUN / "path"))
from teacher import archive, LAB, NS
from spectrum.features.renko import build_bricks

SCALES = [.5, 1., 1.5, 2., 5.]
FIELDS = ["dir", "log_elapsed", "log_since", "trend8", "efficiency8",
          "log_contracts_per_dollar", "aggressor", "late_aggressor",
          "resistance_distance", "resistance_reactions", "resistance_age",
          "support_distance", "support_reactions", "support_age"]


@njit(cache=True)
def historical_zones(published, levels, sides, queries, prices, zero, step):
    # Storage bounds do not affect discoveries or the set eligible at a query.
    lo = min(levels.min(), prices.min())
    hi = max(levels.max(), prices.max())
    offset = (lo-zero)//step-2
    n = (hi-zero)//step-offset+4
    counts = np.zeros((2, n), np.int64)
    first = np.zeros((2, n), np.int64)
    result = np.full((len(queries), 6), np.nan)
    i = 1
    for j in range(len(queries)):
        while i < len(levels) and published[i] <= queries[j]:
            if sides[i] != sides[i-1]:
                k = (levels[i-1]-zero)//step-offset
                polarity = 0 if sides[i-1] > 0 else 1
                if counts[polarity, k] == 0:
                    first[polarity, k] = published[i]
                counts[polarity, k] += 1
            i += 1
        for polarity in range(2):
            # Allow exact touch; equality is an actionable location.
            k = (-( (zero-prices[j])//step) if polarity == 0 else
                 (prices[j]-zero)//step)-offset
            direction = 1 if polarity == 0 else -1
            while k >= 0 and k < n:
                if counts[polarity, k] >= 2:
                    level = zero + (k+offset)*step
                    result[j, 3*polarity] = abs(level-prices[j])/step
                    result[j, 3*polarity+1] = np.log1p(counts[polarity,k])
                    result[j, 3*polarity+2] = np.log1p((queries[j]-first[polarity,k])/NS)
                    break
                k += direction
    return result


def packets(t, mid, trades, scale, zero):
    step = int(round(scale*NS))
    aligned = np.flatnonzero((mid-zero)%step == 0)
    if not len(aligned):
        return None
    start = aligned[0]
    df = build_bricks(t[start:],mid[start:],*trades,step_nano=step)
    df = df[df.complete].copy()
    if df.empty:
        return None
    progress = df.progress_ticks*.1
    effort = df.volume.div(progress.abs().where(progress.ne(0)))
    trend = (df.direction * df.batch_size).rolling(8,min_periods=2).sum()
    trend /= df.batch_size.rolling(8,min_periods=2).sum()
    straight = progress.rolling(8,min_periods=2).sum().div((df.path_ticks*.1).rolling(8,min_periods=2).sum())
    state = np.column_stack([df.direction,np.log1p(df.duration_s),trend,straight,np.log1p(effort),
                             df.imbalance,df.late_imbalance])
    return (df.end_ns.to_numpy(), np.rint(df.close_px.to_numpy()*NS).astype("int64"),
            df.direction.to_numpy(),state)


def sample(t, mid, trades, zero, rows):
    grid = {s:packets(t,mid,trades,s,zero) for s in SCALES}
    records = []
    for src,g in rows.groupby("scale", sort=False):
        ticks = grid[src][0]
        last = ticks.searchsorted(g.signal_ns)
        np.testing.assert_array_equal(ticks[last],g.signal_ns)
        history = last[:,None]+np.arange(-7,1)
        ok = history>=0
        indices, back = np.unique(history[ok],return_inverse=True)
        query = ticks[indices]
        prices = mid[t.searchsorted(query)]
        by_clock = []
        for scale in SCALES:
            values = np.full((len(query),len(FIELDS)),np.nan)
            pack = grid[scale]
            if pack is not None:
                close,levels,side,features = pack
                visible = close.searchsorted(query,side="right")-1
                live = visible>=0
                idx = visible[live]
                values[live,:2] = features[idx,:2]
                values[live,2] = np.log1p((query[live]-close[idx])/NS)
                values[live,3:8] = features[idx,2:]
                values[:,8:] = historical_zones(close,levels,side,query,prices,zero,int(scale*NS))
            by_clock.append(values)
        values = np.stack(by_clock,axis=1)
        result = np.full((*history.shape,len(SCALES),len(FIELDS)),np.nan,np.float32)
        result[ok] = values[back]
        direction = g.side.to_numpy()[:,None,None]
        for col in [0,3,4,6,7]:
            result[:,:,:,col] *= direction
        shorts = g.side.to_numpy()<0
        result[shorts,:,:,8:14] = result[shorts,:,:,8:14][...,[3,4,5,0,1,2]]
        records.extend(zip(g.origin_id.to_numpy(),result))
    return records


def one_day(item,catalog,session,verify=False):
    day,rows = item
    lo,hi = archive.session_hours.session_bounds_ns(day)
    records = []
    for utc,g in rows.groupby("utc_date"):
        q = pq.read_table(Path(catalog[utc][0]["market"])/"quotes.parquet",columns=archive.QCOL,
                          filters=[("available_ns",">=",lo),("available_ns","<",hi)])
        d = {k:q[k].to_numpy() for k in archive.QCOL}
        keep = np.r_[np.diff(d["available_ns"])!=0,True]
        d = {k:v[keep] for k,v in d.items()}
        tr = pq.read_table(archive.replay.TRADES/"trades"/(utc+".parquet"),columns=["ts_recv","size","side"],
                           filters=[("ts_recv",">=",lo),("ts_recv","<",hi)])
        tt = tr["ts_recv"].to_numpy()
        ag = tr["side"].to_numpy()
        trades = (tt,tr["size"].to_numpy(),np.select([ag==66,ag==65],[1,-1],0))
        groups = {d["available_ns"][l]:(l,r) for l,r in archive.runs(d)}
        for start,batch in g.groupby("segment_start"):
            l,r = groups[start]
            t = d["available_ns"][l:r]
            mid = (d["bid_nano"][l:r]+d["ask_nano"][l:r])//2
            keep = np.r_[True,np.diff(mid)!=0]
            keep[-1] = True
            t,mid = t[keep],mid[keep]
            if verify:
                stop = int(batch.signal_ns.max())
                cut = t.searchsorted(stop,side="right")
                end = tt.searchsorted(stop,side="right")
                used = tuple(x[:end] for x in trades)
                t,mid = t[:cut],mid[:cut]
            else:
                used = trades
            zero = int(session.loc[(day,batch.symbol.iat[0]),"zero"])
            records.extend(sample(t,mid,used,zero,batch))
    return records


def main():
    folder = LAB/"gc_session_trend_20261124/data"
    source = pd.read_parquet(folder/"opportunities.parquet")
    rows = source[source.fixed_slot].sort_values(["signal_ns","origin_id"])
    sessions = pd.read_csv(folder/"sessions.csv").set_index(["date","symbol"])
    cat = archive.replay.source_catalog()
    groups = list(rows.groupby("date"))
    ordered = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j,values in enumerate(pool.map(lambda item:one_day(item,cat,sessions),groups)):
            ordered.update(values)
            if j%40==0: print(j+1,len(ordered),flush=True)
    keys = rows.origin_id.to_numpy()
    assert len(ordered)==len(keys)
    seq = np.stack([ordered[k] for k in keys])
    for j in np.linspace(0,len(groups)-1,16,dtype=int):
        day,dayrows = groups[j]
        point = dayrows.iloc[[len(dayrows)//2]]
        for k,values in one_day((day,point),cat,sessions,True):
            np.testing.assert_allclose(values,ordered[k],equal_nan=True)
    np.savez_compressed(HERE/"sequence.npz",origin_id=keys,seq=seq)
    (HERE/"verification.json").write_text(json.dumps(dict(rows=len(rows),full_prefix_replays=16,
        scales=SCALES,fields=FIELDS,shape=list(seq.shape),last_coverage=np.isfinite(seq[:,-1]).mean(axis=0).tolist()),indent=2))
    print("completed",seq.shape,flush=True)


if __name__=="__main__":
    main()
