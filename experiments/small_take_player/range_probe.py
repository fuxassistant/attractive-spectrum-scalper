"""Secondary market-order study on the walls of an already observed POI congestion."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import accounts, learn
from .build import paths
from .context import Context
from .inputs import HISTORY, MS100, NS, OUT, RESULTS, book, folder, is_sep


DEST=OUT/"range"


def day_build(job):
    day,seeds=job
    dest=DEST/"days"
    if (dest/(day+"_paths.parquet")).exists():
        return
    symbol="GCZ6" if is_sep(day) else HISTORY[day]["symbol"]
    ctx=Context(day,symbol,book(day))
    sec=pd.read_parquet(folder(day)/"seconds.parquet",columns=["t","entry","bid","ask"])
    prices=((sec.bid+sec.ask)*10).round().to_numpy()
    allowed=sec.entry.to_numpy()
    visited=set()
    entries,states,outcomes,all_seeds=[],[],[],[]
    for r in seeds.itertuples():
        seed=int(r.visit_ns)
        s=ctx.grid.searchsorted(seed)
        j=ctx.t.searchsorted(seed,"right")-1
        back=ctx.t.searchsorted(seed-300*NS,"right")-1
        audit=dict(id=r.id,seed_ns=seed,day=day,signal_ns=-1,width=np.nan,side=0)
        all_seeds.append(audit)
        if back<0 or s<300 or ctx.seg[j]<0 or ctx.seg[back]!=ctx.seg[j]:
            audit["status"]="history_gap"
            continue
        assert ctx.grid[s]==seed
        old=prices[s-300:s+1]
        lo,hi=old.min(),old.max()
        width=(hi-lo)/20
        audit["width"]=width
        if not 2<=width<=8:
            audit["status"]="width"
            continue
        end=ctx.t.searchsorted(seed+60*NS,"right")
        valid=ctx.seg[j:end]==ctx.seg[j]
        breaks=np.flatnonzero(~valid)
        cut=j+breaks[0] if len(breaks) else end
        route=ctx.mid[j:cut]
        meets=np.flatnonzero((route<=lo+4)|(route>=hi-4))
        if not len(meets):
            audit["status"]="gap" if len(breaks) or seed+60*NS>ctx.t[-1] else "no_touch"
            continue
        k=j+int(meets[0])
        signal=max(seed,int(ctx.t[k]))
        price=ctx.mid[k]
        if price<lo-6 or price>hi+6:
            audit["status"]="overshoot"
            continue
        side=1 if price<=lo+4 else -1
        if (signal,side) in visited:
            audit["status"]="duplicate"
            continue
        grid=ctx.grid.searchsorted(signal,"right")-1
        if grid<0 or not allowed[grid] or signal-ctx.t[k]>NS:
            audit["status"]="admission"
            continue
        visited.add((signal,side))
        key=SimpleNamespace(id=r.id,day=day,scale=float(np.floor(width)),family="range",
                            symbol=symbol,priority=0,signal_ns=signal,
                            entry_ns=signal+MS100,side=side)
        audit.update(status="offer",signal_ns=signal,side=side)
        for relative in (1,-1):
            x,state,y=paths(ctx,key,relative,False)
            entries.append(x)
            if state is not None:
                states.append(state)
            outcomes.append(y)
    for tag,rows in [("entries",entries),("states",states),("seeds",all_seeds),("paths",outcomes)]:
        pd.DataFrame(rows).to_parquet(dest/(day+"_"+tag+".parquet"),index=False)


def main():
    (DEST/"days").mkdir(parents=True,exist_ok=True)
    points=pd.read_parquet(RESULTS/"poi_range_ssl/origins.parquet",columns=["date","visit_ns"])
    from .range_transfer import september
    points=pd.concat([points,september()],ignore_index=True)
    points=points[points.date.ge("2026-04-01")].sort_values("visit_ns").reset_index(drop=True)
    # Sorting keys within a source day is by the actual new signal, not by the parent announcement.
    points["id"]=np.arange(len(points))
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(day_build,points.groupby("date")))
    seeds=learn.read_frames("seeds",DEST)
    events=seeds[seeds.status.eq("offer")].sort_values(["signal_ns","seed_ns","id"])
    assert not events.duplicated(["signal_ns","side"]).any()
    with threadpool_limits(limits=2):
        learn.main(DEST,len(events),False)
    accounts.main(DEST)
    seeds.to_parquet(DEST/"organizer.parquet",index=False)


if __name__=="__main__":
    main()
