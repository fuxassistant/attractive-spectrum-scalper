"""Rebuild positive-size, two-sided XAUUSD displayed quotes from atomic cTrader packets."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

from .build import sha256, write_json

SOURCE = Path("D:/Depth/CTS 2/xau-usd parser/dataset")
DATES = ["2026-08-10","2026-08-11","2026-08-12","2026-08-13","2026-08-14"]
PRICE_SCALE = 100000
NS = 10**9


class VisibleBook:
    """Store current quote-id ownership and positive aggregate display by raw integer price."""
    def __init__(self):
        self.ids = {}
        self.bids = {}
        self.asks = {}

    def discard(self, key):
        prev = self.ids.pop(key, None)
        if prev is None:
            return False
        is_bid, px, size = prev
        levels = self.bids if is_bid else self.asks
        remaining = levels[px] - size
        if remaining:
            levels[px] = remaining
        else:
            del levels[px]
        return True

    def apply(self, new, deleted):
        missing = sum(not self.discard(k) for k in deleted)
        for row in new:
            key, bid, ask, size = row["id"], row["bid"], row["ask"], row["size"]
            self.discard(key)
            if size <= 0 or bool(bid) == bool(ask):
                continue
            is_bid, px = bool(bid), bid or ask
            levels = self.bids if is_bid else self.asks
            levels[px] = levels.get(px,0) + size
            self.ids[key] = is_bid, px, size
        return missing

    def top(self):
        if not self.bids or not self.asks:
            return (0,0,0,0)
        bid, ask = max(self.bids), min(self.asks)
        return bid, ask, self.bids[bid], self.asks[ask]


def run(source, out):
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"protocol.json",dict(dates=DATES,source=sha256(Path(__file__)),instrument="XAUUSD/41",price_scale=PRICE_SCALE,
               clock="collector_recv_ns",economic_interpretation="top positive displayed size, no guaranteed execution",
               continuity="packet order; clear on reconnect or sequence gap; initial bilateral fresh snapshot with no deletes needed; <= 5s gaps"))
    book=VisibleBook();epoch=0;last_conn=last_seq=last_clock=-1;anchored=False
    valid_prev=False;records=[];watermark=-1
    for date in DATES:
        root=source/("date="+date)
        meta=orjson.loads((root/"raw_depth_events.meta.json").read_bytes())
        if not (root/"COMPLETE").is_file() or not meta["complete"]:raise ValueError("Incomplete packet partition")
        file=root/"raw_depth_events.ndjsonl";digest=hashlib.sha256()
        n=meta["events_written_day"];buf=np.empty((n,7),np.int64)
        unknown=outage=duplicate=backwards=initial=discont=0;largest_regression=0
        with file.open("rb") as stream:
            for i,line in enumerate(stream):
                digest.update(line);event=orjson.loads(line)
                if event["symbol_name"]!="XAUUSD" or event["symbol_id"]!=41:raise ValueError("Unexpected symbol")
                seq=event["event_seq"];conn=event["connection_seq"];ts=event["collector_recv_ns"]
                new=event["new_quotes_raw"];deleted=event["deleted_quote_ids_raw"]
                if len(new)!=event["new_count"] or len(deleted)!=event["deleted_count"]:raise ValueError("Packet size mismatch")
                noncontinuous = conn!=last_conn or seq!=last_seq+1
                if noncontinuous:
                    book=VisibleBook();anchored=False;discont+=1
                if not anchored and not deleted and any(q["bid"] and q["size"]>0 for q in new) and any(q["ask"] and q["size"]>0 for q in new):
                    book=VisibleBook();anchored=True;initial+=1
                unknown+=book.apply(new,deleted)
                bid,ask,bs,az=book.top()
                if last_clock>ts:backwards+=1
                rollback=ts<watermark
                if rollback:largest_regression=max(largest_regression,watermark-ts)
                # Preserve wire order and invalidate the entire interval of a backwards wall clock.
                # The maximum previous receive stamp bounds when the later packet could have been observed.
                watermark=max(watermark,ts)
                if ts==last_clock:duplicate+=1
                if ts-last_clock>5*NS:outage+=1
                good=anchored and bool(bid and ask>bid) and not rollback
                if good and (not valid_prev or noncontinuous or ts-last_clock>5*NS):epoch+=1
                buf[i]=(watermark,bid,ask,bs,az,epoch if good else -1,seq)
                valid_prev=good;last_clock=ts;last_conn=conn;last_seq=seq
        if i+1!=n:raise ValueError(f"Noncanonical packet count {date}: {i+1}/{n}")
        z=pd.DataFrame(buf,columns=["recv_ns","bid_raw","ask_raw","bid_size","ask_size","segment","event_seq"])
        f=out/(date+".parquet");z.to_parquet(f,index=False,compression="zstd")
        valid=z.segment.ge(0);spread=(z.ask_raw-z.bid_raw)[valid]/PRICE_SCALE
        records.append(dict(partition=date,packets=n,valid=int(valid.sum()),segments=int(z.segment[valid].nunique()),fresh_snapshots=initial,
                continuity_resets=discont,gaps_over_5s=outage,unknown_delete_ids=unknown,tied_clocks=duplicate,
                backwards_events=backwards,max_backward_ns=largest_regression,
                first_utc=str(pd.Timestamp(z.recv_ns.iloc[0],tz="UTC")),last_utc=str(pd.Timestamp(z.recv_ns.iloc[-1],tz="UTC")),
                median_packet_spread=spread.median(),p90_packet_spread=spread.quantile(.90),raw_sha=digest.hexdigest(),quote_sha=sha256(f)))
        pd.DataFrame(records).to_csv(out/"source_audit.csv",index=False)
        print(date,n,int(valid.sum()),initial,unknown,flush=True)
    write_json(out/"complete.json",{r["partition"]:r["quote_sha"] for r in records})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("--source",type=Path,default=SOURCE)
    a=p.parse_args();run(a.source,a.out)
