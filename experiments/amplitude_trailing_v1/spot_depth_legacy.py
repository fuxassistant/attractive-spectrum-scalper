"""Training-only archived cTrader projected quotes, with packet-level admission and exact source lineage."""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

from .build import sha256, write_json
from .spot_depth_tape import NS

SOURCE = Path("D:/Depth/CTS 2/copy xau-usd parser/daemon_new")
FILE = re.compile(r"depth_quotes-(Jan|Feb|March)-(\d{1,2})\.parquet", re.I)


@njit(cache=True)
def packets(t, ids, bid, ask, size, deleted):
    # Caller groups projector rows by receipt time and applies the collector's NEW-then-DELETE semantics.
    # Fixed, bounded quote table for this stream; refuse truncated books instead of silently dropping IDs.
    capacity=512
    keys=np.empty(capacity,np.int64);prices=np.empty(capacity,np.int64);vol=np.empty(capacity,np.int64)
    side=np.empty(capacity,np.bool_);born=np.empty(capacity,np.int64);count=0
    output=np.empty((len(t),7),np.int64);n=0;epoch=0;gap_time=0;last_good=False;anchored=False
    i=0;orphans=0;crossed=0;bad_ties=0
    while i<len(t):
        ts=t[i];j=i+1
        while j<len(t) and t[j]==ts:j+=1
        if i>0 and ts<t[i-1]:raise ValueError("Unordered receive stamps in flattened source")
        if i==0 or ts-t[i-1]>5*NS:gap_time=ts;last_good=False
        packet_deleted=0;packet_bid=0;packet_ask=0
        for q in range(i,j):
            old=-1
            for p in range(count):
                if keys[p]==ids[q]:old=p;break
            if old>=0:
                count-=1
                keys[old]=keys[count];prices[old]=prices[count];vol[old]=vol[count];side[old]=side[count];born[old]=born[count]
            if deleted[q]:
                packet_deleted+=1
                if old<0:orphans+=1
                continue
            if packet_deleted:bad_ties+=1
            if size[q]<=0 or ((bid[q]>0)==(ask[q]>0)):continue
            if count>=capacity:raise ValueError("Too many active depth IDs")
            keys[count]=ids[q];side[count]=bid[q]>0;vol[count]=size[q];born[count]=ts
            prices[count]=bid[q] if side[count] else ask[q]
            if side[count]:packet_bid+=1
            else:packet_ask+=1
            count+=1
        if not anchored and packet_deleted==0 and packet_bid>=2 and packet_ask>=2:anchored=True
        bb=0;aa=2**61;bs=0;az=0;oldest=ts
        for p in range(count):
            oldest=min(oldest,born[p])
            if side[p]:
                if prices[p]>bb:bb=prices[p];bs=0
                if prices[p]==bb:bs+=vol[p]
            else:
                if prices[p]<aa:aa=prices[p];az=0
                if prices[p]==aa:az+=vol[p]
        good=anchored and bs>0 and az>0 and bb<aa and oldest>=gap_time
        if bs>0 and az>0 and bb>=aa:crossed+=1
        if good and not last_good:epoch+=1
        output[n,0]=ts;output[n,1]=bb;output[n,2]=aa if az>0 else 0
        output[n,3]=bs;output[n,4]=az;output[n,5]=epoch if good else -1;output[n,6]=n
        n+=1;i=j;last_good=good
    return output[:n],orphans,crossed,bad_ties


def run(source,out):
    out.mkdir(parents=True,exist_ok=False)
    paths=sorted(p for p in source.glob("*.parquet") if FILE.fullmatch(p.name))
    write_json(out/"protocol.json",dict(source=sha256(Path(__file__)),source_collector=sha256(source.parent/"tradeDaemon.py"),
              files=[p.name for p in paths],first="2026-01-01",last_exclusive="2026-04-01",
              filter="unqualified daily filename Jan/Feb/March only; only the labelled UTC day's 00:00..20:45 is eligible",
              input="one receive timestamp per flattened cTrader event. Disk order within ties varies. With unique NEW ids, same-packet NEW and DELETE denotes a zero-duration quote. Apply NEW then DELETE as in source collector before publishing; symbol attribution from archive/collector, no per-row symbol id",
              quote="start after explicit bilateral seed. After each >5s hole require turnover of all earlier live IDs"))
    history=[];complete={}
    for p in paths:
        mat=FILE.fullmatch(p.name);month={"jan":1,"feb":2,"march":3}[mat.group(1).lower()]
        date=f"2026-{month:02d}-{int(mat.group(2)):02d}"
        fr=pq.read_table(p).to_pandas()
        typ=fr.type.to_numpy()
        if not fr.type.isin(["new","deleted"]).all():raise ValueError("Unsupported depth record")
        ts=fr.timestamp.astype("int64").to_numpy()
        if np.any(np.diff(ts)<0):
            history.append(dict(date=date,source=p.name,admissible=False,reason="receive_clock_regression",raw_sha=sha256(p)))
            continue
        deleted=typ=="deleted"
        if fr.loc[~deleted,"quote_id"].duplicated().any():
            history.append(dict(date=date,source=p.name,admissible=False,reason="reused_new_quote_id",raw_sha=sha256(p)))
            continue
        order=np.lexsort((deleted,ts))
        args=[fr[k].to_numpy(dtype=np.int64)[order] for k in ["quote_id","bid","ask","size"]]
        try:
            b,un,cross,mixed=packets(ts,*args,deleted[order])
        except ValueError as exc:
            history.append(dict(date=date,source=p.name,admissible=False,reason=str(exc),raw_sha=sha256(p)))
            print(date,str(exc),flush=True)
            continue
        q=pd.DataFrame(b,columns=["recv_ns","bid_raw","ask_raw","bid_size","ask_size","segment","event_seq"])
        start=pd.Timestamp(date,tz="UTC").value
        q=q[q.recv_ns.between(start,start+86400*NS-1)].copy()
        available=(q.segment>=0);pcent=available.mean() if len(q) else 0.
        admissible=pcent>=.95 and mixed==0
        record=dict(date=date,source=p.name,raw_sha=sha256(p),admissible=bool(admissible),rows=len(fr),packets=len(q),
                    valid=int(available.sum()),ratio=pcent,orphan_deletes=un,crossed=cross,mixed_order=mixed,
                    median_spread=(q.ask_raw-q.bid_raw)[available].median()/100000 if available.any() else None)
        if admissible:
            dest=out/(date+".parquet");q.to_parquet(dest,index=False,compression="zstd");complete[date]=sha256(dest)
        history.append(record);pd.DataFrame(history).to_csv(out/"source_audit.csv",index=False)
        print(date,len(q),round(pcent,3),mixed,admissible,flush=True)
    pd.DataFrame(history).to_csv(out/"source_audit.csv",index=False)
    write_json(out/"complete.json",complete)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("--source",type=Path,default=SOURCE)
    a=p.parse_args();run(a.source,a.out)
