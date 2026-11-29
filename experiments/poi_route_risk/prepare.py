"""Causal four-clock GC map and exact trade VWAP on a one-second observation grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from spectrum.features.renko import _crossings

NS = 10**9
SCALES = (50, 100, 200, 500)
ROOT = Path("data/derived/full_mbo_v1")
TAPE = Path("data/derived/trades_v1")
OUT = Path("research_results/poi_route_risk")
CACHE = OUT/"map"


def clock(day, hm, tz):
    return pd.Timestamp(f"{day} {hm}", tz=tz).value


def catalog():
    market = json.loads((ROOT/"training_catalog.json").read_text())["captures"]
    tape = {r["date"]:r for r in json.loads((TAPE/"trades_manifest.json").read_text())["days"]}
    result = []
    for r in sorted(market,key=lambda x:x["date"]):
        if not r["eligible"] or r["date"] not in tape:
            continue
        m = tape[r["date"]]
        if (r["symbol"],r["key"]) != (m["symbol"],m["capture"]):
            raise ValueError(f"Source mismatch for {r['date']}")
        result.append(dict(date=r["date"],key=r["key"],symbol=r["symbol"],sha=m["file"]["sha256"]))
    by_date = {r["date"]:r for r in result}
    for r in result:
        prev = str(np.busday_offset(r["date"],-1))
        r["previous"] = prev if by_date.get(prev,{}).get("symbol")==r["symbol"] else None
    return result


def quotes(r):
    cols = ["available_ns","bid_nano","ask_nano","valid","epoch"]
    q = pq.read_table(ROOT/"market"/r["key"]/"quotes.parquet",columns=cols,use_threads=False)
    t,b,a,valid,epoch = (q[c].to_numpy() for c in cols)
    if (np.diff(t)<0).any():
        raise ValueError("Publication clock reversed")
    valid = valid & (b>0) & (a>b)
    if np.any(t[1:]==t[:-1]):
        start = np.r_[0,np.flatnonzero(t[1:]!=t[:-1])+1]
        last = np.r_[start[1:]-1,len(t)-1]
        valid = np.logical_and.reduceat(valid,start) & (epoch[start]==epoch[last])
        t,b,a,epoch = t[last],b[last],a[last],epoch[last]
    new = np.r_[True,(np.diff(t)>15*NS)|(epoch[1:]!=epoch[:-1])|~valid[1:]|~valid[:-1]]
    group = new.cumsum().astype("int32")
    group[~valid] = -1
    return t,b,a,group,epoch


def trade_windows(t, price, size, grid, london):
    if np.any(np.diff(t)<0) or np.any(size<=0) or np.any(~np.isfinite(price)):
        raise ValueError("Malformed execution tape")
    # Centring prices avoids subtracting two large near-equal second moments.
    origin = price[0] if len(price) else 0.
    x = price-origin
    volume = np.r_[0.,np.cumsum(size,dtype=float)]
    value = np.r_[0.,np.cumsum(size*x)]
    square = np.r_[0.,np.cumsum(size*x*x)]
    right = t.searchsorted(grid,side="right")
    result = {}
    for name in (60,300,1800,"lon"):
        if name=="lon":
            left = np.minimum(right,t.searchsorted(london,side="left"))
        else:
            left = t.searchsorted(grid-name*NS,side="right")
        qty = volume[right]-volume[left]
        mean = np.divide(value[right]-value[left],qty,out=np.full(len(grid),np.nan),where=qty>0)
        var = np.divide(square[right]-square[left],qty,out=np.full(len(grid),np.nan),where=qty>0)-mean**2
        result[f"vw{name}"] = origin+mean
        result[f"sd{name}"] = np.sqrt(np.maximum(var,0))
        if name==300:
            result["volume300"] = qty
    return result


def build_clocks(t,b,a,group):
    brick_parts, marks = [], []
    breaks = np.r_[0,np.flatnonzero(np.diff(group)!=0)+1,len(t)]
    for l,r in zip(breaks[:-1],breaks[1:]):
        if group[l]<0 or r-l<2:
            continue
        mid = (b[l:r]+a[l:r])//2
        ix = np.r_[0,np.flatnonzero(mid[1:]!=mid[:-1])+1]
        if len(ix)<2:
            continue
        mid = mid[ix]
        for sc in SCALES:
            re = np.asarray(_crossings(mid,int(sc*10_000_000),2),dtype="int64")[:-1]
            if not len(re):
                continue
            j,op,cl,di,_,batch = re.T
            ends = t[l+ix[j]]
            brick_parts.append(pd.DataFrame(dict(t=ends,sc=sc,seg=group[l],px=cl/NS,di=di,batch=batch)))
            changes = np.r_[0,np.flatnonzero(np.diff(di)!=0)+1,len(di)]
            for p,q in zip(changes[:-1],changes[1:]):
                if p>0:
                    marks.append((ends[p],ends[p-1],sc,cl[p-1]/NS,0,di[p-1],group[l]))
                if q-p>=3:
                    triples = np.flatnonzero(ends[p+2:q]-ends[p:q-2] <= 180*(sc/100)*NS)
                    if len(triples):
                        u = p+triples[0]
                        marks.append((ends[u+2],ends[u],sc,op[u]/NS,1,di[u],group[l]))
    fields = ["t","sc","seg","px","di","batch"]
    bricks = pd.concat(brick_parts,ignore_index=True) if brick_parts else pd.DataFrame(columns=fields)
    zones = pd.DataFrame(marks,columns=["t","born","sc","px","origin","di","seg"])
    zones["center"] = np.floor(zones.px.astype(float)*2+.5)/2
    return bricks.sort_values("t",kind="stable"), zones.sort_values("t",kind="stable")


def prepare_day(r):
    day = r["date"]
    path = TAPE/(day+".parquet")
    with path.open("rb") as fh:
        if hashlib.file_digest(fh,"sha256").hexdigest()!=r["sha"]:
            raise ValueError("Trade checksum differs from capture manifest")
    tr = pd.read_parquet(path,columns=["ts_recv","price","size"])
    t,b,a,group,epoch = quotes(r)
    midnight = clock(day,"00:00","UTC")
    grid = np.arange(midnight,clock(day,"17:00","America/New_York")+NS,NS)
    idx = np.maximum(t.searchsorted(grid,side="right")-1,0)
    good = (t[idx]<=grid)&(grid-t[idx]<=15*NS)&(group[idx]>=0)
    s = pd.DataFrame(dict(t=grid,seg=np.where(good,group[idx],-1),
                          bid=np.where(good,b[idx]/NS,np.nan),ask=np.where(good,a[idx]/NS,np.nan)))
    f = pd.read_parquet(ROOT/"features"/r["key"]/"features.parquet",columns=["available_ns","entry_allowed","epoch"])
    ft = f.available_ns.to_numpy()
    if np.any(np.diff(ft)<0):
        raise ValueError("Admission clock reversed")
    j = np.maximum(ft.searchsorted(grid,side="right")-1,0)
    london = clock(day,"08:00","Europe/London")
    s["entry"] = (good & (grid>=london) & (ft[j]<=grid)&(grid-ft[j]<=5*NS)
                  & f.entry_allowed.to_numpy()[j] & (epoch[idx]==f.epoch.to_numpy()[j]))
    for k,v in trade_windows(tr.ts_recv.to_numpy(),tr.price.to_numpy(),tr["size"].to_numpy(),grid,london).items():
        s[k] = v
    end = t.searchsorted(grid[-1],side="right")
    bricks,zones = build_clocks(t[:end],b[:end],a[:end],group[:end])
    folder = CACHE/day
    folder.mkdir(parents=True,exist_ok=True)
    for name,data in (("seconds",s),("bricks",bricks),("zones",zones)):
        data.to_parquet(folder/(name+".parquet"),index=False,compression="zstd")
    return len(zones)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--dates",nargs="*")
    args = parser.parse_args()
    days = [r for r in catalog() if not args.dates or r["date"] in args.dates]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(prepare_day,days)):
            if i%25==0:
                print(f"Mapped {i+1}/{len(days)}",flush=True)
    if not args.dates:
        (OUT/"sources.json").write_text(json.dumps(days,indent=2))


if __name__=="__main__":
    main()
