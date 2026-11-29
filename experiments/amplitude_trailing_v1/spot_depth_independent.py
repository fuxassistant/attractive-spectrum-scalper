"""External raw-book, quote order, coverage, and execution audit of the spot action study."""
import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import orjson
import pandas as pd

from .verify import Checks, _sha, replay

NS=10**9
ROOT=Path("research_results/amplitude_trailing_v1")
OUT=ROOT/"spot_depth_independent_v1"
NATIVE=Path("D:/Depth/CTS 2/xau-usd parser/dataset")
LEGACY=Path("D:/Depth/CTS 2/copy xau-usd parser/daemon_new")
DATES=[f"2026-08-{i:02d}" for i in range(10,15)]


def save(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    temp=OUT/(name+".partial")
    temp.write_text(json.dumps(value,indent=2,default=lambda x:x.item()),encoding="utf8")
    temp.replace(OUT/name)


def observe(book):
    bids={};asks={}
    for side,px,size,_ in book.values():
        target=bids if side==1 else asks
        target[px]=target.get(px,0)+size
    if not bids or not asks:return (0,0,0,0)
    b=max(bids);a=min(asks)
    return b,a,bids[b],asks[a]


def insert(book,entries,stamp):
    for row in entries:
        uid,bid,ask,qty=row["id"],row["bid"],row["ask"],row["size"]
        if qty>0 and (bid>0)!=(ask>0):
            book[uid]=(1 if bid else -1,bid or ask,qty,stamp)
        else:
            book.pop(uid,None)


def august():
    OUT.mkdir(parents=True,exist_ok=True)
    tape=ROOT/"spot_depth_august_v2"
    expected=pd.read_csv(tape/"source_audit.csv").set_index("partition")
    latest=-1;prev_conn=prev_seq=prev_time=-1;prev_valid=False;epoch=0
    anchored=False;start_gap=-1;book={};alternate=None;records=[]
    for date in DATES:
        raw=NATIVE/("date="+date)/"raw_depth_events.ndjsonl"
        a=pd.read_parquet(tape/(date+".parquet")).to_numpy(np.int64)
        c=Counter();valid_strict=[];digest=hashlib.sha256();examples=[];gap_span=[]
        with raw.open("rb") as stream:
            for i,line in enumerate(stream):
                digest.update(line);v=orjson.loads(line)
                t=v["collector_recv_ns"];seq=v["event_seq"];con=v["connection_seq"]
                new=v["new_quotes_raw"];gone=v["deleted_quote_ids_raw"]
                if v["symbol_id"]!=41 or v["symbol_name"]!="XAUUSD":raise ValueError("Instrument differs")
                reset=prev_conn!=con or seq!=prev_seq+1
                if reset:book={};alternate=None;anchored=False;c["sequence_or_connection_reset"]+=1
                if prev_time>=0 and t-prev_time>5*NS:
                    c["gaps_5s"]+=1;c["gap_elapsed_ns"]+=t-prev_time
                    gap_span.append((prev_time,t,reset));start_gap=t
                if not anchored and not gone and any(q["bid"] and q["size"]>0 for q in new) and any(q["ask"] and q["size"]>0 for q in new):
                    anchored=True;book={};alternate=None;c["fresh_bilateral"]+=1
                if not anchored:c["unanchored_packets"]+=1
                newids=[q["id"] for q in new]
                common=set(newids).intersection(gone)
                if common:
                    c["same_packet_overlap"]+=1;c["same_packet_ids"]+=len(common)
                    if alternate is None:alternate=book.copy()
                    if len(examples)<5:examples.append([seq,t,len(common),len(new),len(gone)])
                c["new_ids"]+=len(newids);c["deleted_ids"]+=len(gone)
                c["duplicate_new_in_packet"]+=len(newids)-len(set(newids))
                c["nonpositive_new"]+=sum(q["size"]<=0 for q in new)
                if alternate is not None:
                    insert(alternate,new,t)
                    for uid in gone:alternate.pop(uid,None)
                for uid in gone:
                    if book.pop(uid,None) is None:c["orphan_deleted"]+=1
                insert(book,new,t)
                if alternate is not None and book==alternate:alternate=None
                top=observe(book)
                if not top[0]:c["not_bilateral"]+=1
                elif top[0]>=top[1]:c["crossed_or_locked"]+=1
                if alternate is not None:
                    alt=observe(alternate)
                    c["different_live_ids"]+=1
                    c["order_changes_bbo_price"]+=top[:2]!=alt[:2]
                    c["order_changes_bbo_price_or_size"]+=top!=alt
                valid=anchored and 0<top[0]<top[1] and t>=latest
                if valid and (not prev_valid or reset or t-prev_time>5*NS):epoch+=1
                latest=max(t,latest)
                predicted=(latest,*top,epoch if valid else -1,seq)
                if not np.array_equal(a[i],predicted):raise ValueError(("Raw book mismatch",date,i,predicted,a[i]))
                if t!=latest:c["wall_clock_rollback_or_catchup"]+=1
                if t==prev_time:c["adjacent_receive_ties"]+=1
                if v["server_event_ts_ns"]==t:c["server_field_equals_receive"]+=1
                if v["server_event_ts_ns"] is None:c["server_field_missing"]+=1
                if valid and start_gap>=0:
                    stale=[(direction,px) for direction,px,_,born in book.values() if born<start_gap]
                    if stale:
                        c["valid_with_inherited_quote"]+=1;valid_strict.append(i)
                        c["valid_with_inherited_best"]+=any(px==(top[0] if side>0 else top[1]) for side,px in stale)
                c["packets"]+=1;c["valid"]+=int(valid)
                prev_conn,prev_seq,prev_time,prev_valid=con,seq,t,valid
        if len(a)!=c["packets"] or expected.loc[date,"raw_sha"]!=digest.hexdigest():
            raise ValueError("Input byte or packet digest differs")
        day_start=pd.Timestamp(date,tz="UTC").value
        dt=np.diff(a[:,0]);inside=(a[:-1,0]>=day_start+900*NS)&(a[1:,0]<=day_start+(20*60+15)*60*NS)
        c["intraday_gaps_over_5s"]=int(((dt>5*NS)&inside).sum())
        c["intraday_gap_seconds"]=float(dt[(dt>5*NS)&inside].sum()/NS)
        c["intraday_longest_gap_seconds"]=float(dt[inside].max()/NS)
        c["strict_unavailable_elapsed_s"]=float(dt[np.asarray([i for i in valid_strict if i<len(dt)],np.int64)].sum()/NS)
        np.savez_compressed(OUT/(date+"_raw_coverage.npz"),strict_unavailable=np.asarray(valid_strict,np.int32),
                            gaps=np.asarray(gap_span,dtype=np.int64))
        records.append(dict(date=date,counts=dict(c),source_sha=digest.hexdigest(),overlap_examples=examples))
        save("august_progress.json",records)
        print(date,c["packets"],c["same_packet_overlap"],c["order_changes_bbo_price"],flush=True)
    save("august_raw.json",dict(status="PASS",source=_sha(Path(__file__)),dates=records))
