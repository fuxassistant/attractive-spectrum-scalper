"""Direct receiver-order replay of the collector archive with observed connection epochs."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from .spot_recover import DEST

COLS=["event_ns","epoch","bid_scaled","ask_scaled","bid_size_raw","ask_size_raw",
      "bid_vwap_1oz_scaled","ask_vwap_1oz_scaled","quote_known","strict_crossed","recovered_crossed","balance_error"]


def walk(levels,buy):
    left=100; value=0
    for price in sorted(levels,reverse=not buy):
        used=min(left,levels[price])
        value+=used*price;left-=used
        if left==0:return value/100.
    return float("nan")


def run():
    start="2026-08-10";folder=DEST/start
    folder.mkdir(parents=True,exist_ok=True)
    q=folder/"packet_quotes.partial"
    files=sorted(Path("D:/Depth/CTS 2/xau-usd parser/dataset").glob("date=2026-08-1[0-5]/raw_depth_events.ndjsonl"))
    assert len(files)==6
    counts=Counter();sources=[];resets=[];writer=None;buf=[]
    high=0;conn=None;seq=0;healthy=False;quotes={};levels=[{},{}]
    def flush():
        nonlocal writer
        if not buf:return
        columns=zip(*buf)
        table=pa.table({k:pa.array(a,type=pa.float64() if "vwap" in k else pa.int64()) for k,a in zip(COLS,columns)})
        if writer is None:writer=pq.ParquetWriter(q,table.schema,compression="zstd")
        writer.write_table(table);buf.clear()
    try:
        for path in files:
            rows=0; packets=0;digest=hashlib.sha256()
            with path.open("rb") as source:
                for line in source:
                    digest.update(line);p=orjson.loads(line);packets+=1
                    assert p["symbol_name"]=="XAUUSD" and p["symbol_id"]==41
                    assert p["new_count"]==len(p["new_quotes_raw"]) and p["deleted_count"]==len(p["deleted_quote_ids_raw"])
                    ns=p["collector_recv_ns"];channel=p["connection_seq"]
                    if channel!=conn:
                        assert conn is None or channel>conn
                        conn=channel;resets.append(dict(seq=p["event_seq"],conn=conn,recv_ns=ns))
                        quotes.clear();levels=[{},{}];healthy=True
                    if p["event_seq"]!=seq+1:healthy=False;counts["sequence_gap"]+=1
                    seq=p["event_seq"]
                    counts["collector_clock_regressions"]+=int(ns<high)
                    counts["equal_clock"]+=int(ns==high)
                    counts["server_after_collector"]+=int(p["server_event_ts_ns"]>ns)
                    mono=ns>=high;high=max(high,ns)
                    for each in p["new_quotes_raw"]:
                        bid=each["bid"] or 0;ask=each["ask"] or 0;qty=each["size"] or 0
                        key=each["id"]
                        if (bid>0)==(ask>0) or qty<0 or key in quotes:
                            healthy=False;counts["bad_new"]+=1;continue
                        side=int(ask>0);px=ask if side else bid
                        quotes[key]=(side,px,qty)
                        if qty:levels[side][px]=levels[side].get(px,0)+qty
                    for key in p["deleted_quote_ids_raw"]:
                        found=quotes.pop(key,None)
                        if found is None:
                            healthy=False;counts["unmatched_delete"]+=1;continue
                        side,px,qty=found
                        if qty:
                            levels[side][px]-=qty
                            if levels[side][px]==0:del levels[side][px]
                    rows+=len(p["rows"])
                    bids,asks=levels
                    b=max(bids,default=0);a=min(asks,default=0)
                    known=healthy and mono and b>0 and a>=b
                    counts["crossed"]+=int(b>a>0)
                    counts["timestamp_inversion_flagged"]+=int(not mono)
                    counts["known"]+=int(known)
                    d_bid=b if bids.get(b,0)>=100 else walk(bids,False)
                    d_ask=a if asks.get(a,0)>=100 else walk(asks,True)
                    buf.append((high,conn,b,a,bids.get(b,0),asks.get(a,0),float(d_bid),float(d_ask),int(known),
                                int(b>a>0),int(b>a>0),0))
                    if len(buf)>=50000:flush()
            meta=json.loads(path.with_name("raw_depth_events.meta.json").read_text())
            assert rows==meta["rows_written_day"] and packets==meta["events_written_day"] and meta["complete"]
            sources.append(dict(path=str(path),rows=rows,groups=packets,sha256=digest.hexdigest()))
            print(path.parent.name,packets,counts["known"],flush=True)
        flush()
    finally:
        if writer:writer.close()
    q.replace(folder/"quotes.parquet")
    info=dict(start=start,files=sources,groups=sum(r["groups"] for r in sources),rows=sum(r["rows"] for r in sources),
              observed_resets=resets,counts=counts,semantics="packet event_seq order, collector_recv_ns, observed connection epochs; regressing clock is unknown until recovery; equal genuine stamps are coalesced atomically when all quotes are valid and in one epoch")
    (folder/"receipt.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    run()
