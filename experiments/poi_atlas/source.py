"""Reconstruct raw F_LAST and action-T data on sampled historical GC contracts."""
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.poi_persistence.transfer import PACK, book
from experiments.poi_route_risk.prepare import NS, ROOT, TAPE
from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource
from .later import OUT


def compare_day(capture,raw):
    date=capture["entry"]["selection"]["date"]
    q=book(raw)
    path=ROOT/"market"/capture["key"]/"quotes.parquet"
    fields=["available_ns","bid_nano","ask_nano","bid_size","ask_size","valid"]
    ref=pq.read_table(path,columns=fields)
    assert len(q)==len(ref)
    np.testing.assert_array_equal(q[:,0],ref["available_ns"].to_numpy())
    left,right=q[:,0].searchsorted([pd.Timestamp(date+" 08:00",tz="Europe/London").value,
                                    pd.Timestamp(date+" 17:00",tz="America/New_York").value])
    for j,field in enumerate(fields[:5]):
        np.testing.assert_array_equal(q[left:right,j],ref[field].slice(left,right-left).to_numpy())
    native=raw[raw["act"]==84]
    existing=TAPE/(date+".parquet")
    if existing.exists():
        trade=pd.read_parquet(existing)
    else:
        assert date=="2026-07-03", date
        midnight=pd.Timestamp(date,tz="UTC").value
        trade=pd.DataFrame(dict(ts_recv=native["ts"],price=native["price"]/NS,size=native["qty"],
                        side=native["side"],sec=(native["ts"]-midnight+NS-1)//NS))
        trade.to_parquet(OUT/"native_40d_recovered_trades_2026-07-03.parquet",index=False)
    for stored,observed in ((trade.ts_recv,native["ts"]),(trade.price,native["price"]/NS),
                            (trade["size"],native["qty"]),(trade.side,native["side"])):
        np.testing.assert_array_equal(stored,observed)
    ends=np.flatnonzero(raw["flags"]&128)
    trade_groups=ends[ends.searchsorted(np.flatnonzero(raw["act"]==84))]
    group_clock=raw["ts"][trade_groups]
    lag=group_clock-native["ts"]
    assert (lag>=0).all()
    return dict(day=date, symbol=capture["entry"]["selection"]["symbol"],
                route=capture["entry"]["route"], trades=len(trade),old_trade_file_present=existing.exists(),
                volume=int(trade["size"].sum()), all_groups=len(q), session_quotes_matched=int(right-left),
                trade_wait_to_group_ns_max=int(lag.max()),trade_before_group_clock=int((lag>0).sum()),
                trade_next_second_if_delayed_to_group=int(((group_clock+NS-1)//NS !=
                                                           (native["ts"]+NS-1)//NS).sum()))


def verify(job):
    member,captures=job
    src=GlbxZipMboSource(member["archive"],member["member"])
    parts={c["key"]:[] for c in captures}
    results=[]
    start=0
    for block in src:
        end=start+len(block)
        for c in captures:
            e=c["entry"]
            left=max(start,e["first_ordinal"])
            right=min(end,e["last_ordinal"]+1)
            if left>=right:
                continue
            rows=block[left-start:right-start]
            pub,ins,ch=e["route"]
            rows=rows[(rows["publisher_id"]==pub)&(rows["instrument_id"]==ins)&(rows["channel_id"]==ch)]
            buf=np.empty(len(rows),dtype=PACK)
            for dest,source in (("ts","ts_recv"),("oid","order_id"),("price","price"),("qty","size"),
                                ("seq","sequence"),("flags","flags")):
                buf[dest]=rows[source]
            buf["act"]=rows["action"].view("u1")
            buf["side"]=rows["side"].view("u1")
            parts[c["key"]].append(buf)
            if e["last_ordinal"]<end:
                raw=np.concatenate(parts.pop(c["key"]))
                assert len(raw)==e["records"]
                results.append(compare_day(c,raw))
                del raw
        start=end
    assert src.compressed_sha256==member["sha256"]
    for result in results:
        result.update(member=member["member"],raw_sha256=src.compressed_sha256)
    return results


def main(missing):
    selected={"2026-07-03"} if missing else {"2026-07-06","2026-07-29","2026-08-14"}
    m=json.loads((ROOT/"manifest.json").read_text())
    caps=[c for c in m["captures"] if c["entry"]["selection"]["date"] in selected
          and not c["entry"]["selection"]["context_only"]]
    assert len(caps)==len(selected)
    jobs=[(s,[c for c in caps if c["entry"]["member_key"]==s["key"]]) for s in m["source_members"]]
    with ProcessPoolExecutor(2) as pool:
        records=[d for r in pool.map(verify,[j for j in jobs if j[1]]) for d in r]
    output="native_40d_recovered_source.json" if missing else "raw_integrity.json"
    (OUT/output).write_text(json.dumps(records,indent=2),encoding="utf8")
    print(records,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover-july3",action="store_true")
    main(parser.parse_args().recover_july3)
