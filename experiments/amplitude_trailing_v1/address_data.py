"""Past explicit messages at a price, with price-distance and stale-window controls.

T is aggressor-side printed size. F is a separate attribution at execution price.
A is displayed new-order size and C reported reduction at its message price.
No inferred refill, unique trader identity or net passive liquidity label is used.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from spectrum.market.queue import capture_tapes

NS=1_000_000_000
TICK=100_000_000
SRC_NAMES=["buy_T","sell_T","unknown_T","bid_F","ask_F","bid_A","ask_A","bid_C","ask_C","M_count"]


@njit(cache=True)
def message_windows(published,raw_price,action,side,size,flags,clocks,addresses):
    result=np.zeros((len(clocks),addresses.shape[1],3,10),dtype=np.float64)
    for k in range(len(clocks)):
        gate=clocks[k]
        left=np.searchsorted(published,gate-70*NS,side="right")
        right=np.searchsorted(published,gate,side="right")
        for i in range(left,right):
            if flags[i]&32:  # Snapshot state is not new trading activity.
                continue
            age=gate-published[i]
            current=age<20*NS
            recent=age<5*NS
            earlier=40*NS<=age<60*NS
            if not current and not earlier:
                continue
            a=action[i]; s=side[i]
            col=-1
            if a==84:
                col=0 if s==66 else 1 if s==65 else 2
            elif a==70 and (s==65 or s==66):
                col=3 if s==66 else 4
            elif a==65 and (s==65 or s==66):
                col=5 if s==66 else 6
            elif a==67 and (s==65 or s==66):
                col=7 if s==66 else 8
            elif a==77:
                col=9
            if col<0:
                continue
            value=size[i] if col!=9 else 1
            for j in range(addresses.shape[1]):
                if abs(raw_price[i]-addresses[k,j])<=TICK:
                    if recent:
                        result[k,j,0,col]+=value
                    if current:
                        result[k,j,1,col]+=value
                    if earlier:
                        result[k,j,2,col]+=value
    return result


def collect(day_rec,tape,study,out):
    date=day_rec["entry"]["selection"]["date"]
    raw=pq.read_table(study/"days"/(date+".parquet"),columns=[
        "origin_ns","scale_s","side","target_frac","gate_ns","setup_px","stop_px"]).to_pandas()
    q=raw[raw.gate_ns>=0].reset_index(drop=True)
    # Many siblings share the same state. This is deliberately a feature-only join.
    native=episodes.load_native(date)
    ix=np.searchsorted(native.t_ns,q.gate_ns,side="right")-1
    quote_side=np.where(q.side==1,native.bid[ix],native.ask[ix])
    center=np.rint(quote_side*10).astype(np.int64)
    entry=np.rint(q.setup_px*10).to_numpy(dtype=np.int64)
    stop=np.rint(q.stop_px*10).to_numpy(dtype=np.int64)
    price=np.stack([center,entry,stop,2*center-entry],axis=1)*TICK
    clocks=q.gate_ns.to_numpy(dtype=np.int64)
    # Only complete exchange groups are exposed, including when several share ts_recv.
    last=np.flatnonzero((tape["flags"]&128)!=0)
    if not len(last) or last[-1]!=len(tape["ts"])-1:
        raise ValueError(f"{date} incomplete capture")
    group_times=tape["ts"][last]
    if np.any(np.diff(group_times)<0):
        raise ValueError(f"{date} nonmonotonic group times")
    published=np.repeat(group_times,np.diff(np.r_[-1,last]))
    if len(native.t_ns)!=len(group_times) or not np.array_equal(native.t_ns,group_times):
        raise ValueError(f"{date} native BBO event publication times differ from the source")
    values=message_windows(published,tape["price"],tape["action"],tape["side"],tape["size"],tape["flags"],clocks,price)
    records={}
    for j,name in enumerate(["mark","trigger","stop","mirror"]):
        records[name+"_tick"]=price[:,j]//TICK
        for h,(win,offset) in enumerate([("5s",5),("20s",20),("prior",60)]):
            li=np.searchsorted(native.t_ns,clocks-offset*NS,side="right")-1
            ok=(li>=0)&(native.segment[np.maximum(li,0)]==native.segment[ix])&(native.segment[ix]>=0)
            for f,feature in enumerate(SRC_NAMES):
                records[f"{name}_{win}_{feature}"]=np.where(ok,values[:,j,h,f],np.nan)
    frame=pd.concat([q.drop(columns=["setup_px","stop_px"]),pd.DataFrame(records)],axis=1)
    fn=out/(date+".parquet")
    tmp=fn.with_suffix(".partial")
    frame.to_parquet(tmp,index=False,compression="zstd")
    tmp.replace(fn)
    return len(frame)


def member_job(args):
    member,days,study,out=args
    selected=[]
    by_key={}
    for r in days:
        d=r["entry"]["selection"]["date"]
        if (out/(d+".parquet")).exists():
            continue
        selected.append(dict(key=r["key"],**{k:r["entry"][k] for k in
                                           ("first_ordinal","last_ordinal","route","records")}))
        by_key[r["key"]]=r
    if not selected:
        return
    for key,tape in capture_tapes(member["archive"],member["member"],selected,block_records=262144):
        n=collect(by_key[key],tape,study,out)
        print(by_key[key]["entry"]["selection"]["date"],n,flush=True)


def build(study,out,workers,pilot):
    cat=episodes._development_catalog()
    files=json.loads((episodes.CATALOG/"run_config.json").read_text())["members"]
    members={m["key"]:m for m in files}
    dates=sorted(cat)[:1] if pilot else sorted(cat)
    groups={}
    for date in dates:
        r=cat[date]
        groups.setdefault(r["entry"]["member_key"],[]).append(r)
    out.mkdir(parents=True,exist_ok=True)
    ds=out/"days";ds.mkdir(exist_ok=True)
    manifest={"dates":dates,"code":sha256(Path(__file__)),"upstream":sha256(study/"complete.json"),
              "members":{k:members[k]["sha256"] for k in groups},"addresses":["current executable side",
              "original entry trigger","original hard stop","equal-distance reflected trigger"],
              "band":"plus/minus 1 tick from the nearest tick; windows are before and including gate"}
    p=out/"protocol.json"
    if p.exists() and json.loads(p.read_text())!=manifest:
        raise ValueError("Address study identity changed")
    p.write_text(json.dumps(manifest,indent=2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(member_job,[(members[k],v,study,ds) for k,v in groups.items()]))
    (out/"complete.json").write_text(json.dumps({d:sha256(ds/(d+".parquet")) for d in dates},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    build(a.study,a.out,a.workers,a.pilot)
