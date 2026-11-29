"""Independent raw DBN-group/price-address reconstruction on development dates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource
from spectrum.market.calendar import MarketCalendar
from .verify import Checks, NS, ROOT, _native, _sources, _sha

TICK=100_000_000
KEY=["origin_ns","scale_s","side","target_frac","gate_ns"]
TYPES=("buy_T","sell_T","unknown_T","bid_F","ask_F","bid_A","ask_A","bid_C","ask_C","M_count")
SAMPLE_DATES=("2025-10-01","2025-11-03","2026-02-02")


def reconstruct(group_ends,group_ns,ordinals,records,clock,centers):
    """Map each route-filtered message to the first source-group close at or
    beyond its native ordinal. The quote proof contains the absolute ordinal.
    """
    gi=group_ends.searchsorted(ordinals,side="left")
    age=clock-group_ns[gi]
    retained=(age>=0)&((records["flags"]&32)==0)
    act,side=records["action"],records["side"]
    result={}
    for name,px in centers.items():
        at_level=retained & (np.abs(records["price"]-px)<=TICK)
        for win,use in [("5s",age<5*NS),("20s",age<20*NS),("prior",(age>=40*NS)&(age<60*NS))]:
            sel=at_level&use
            types={
                "buy_T":(act==b"T")&(side==b"B"), "sell_T":(act==b"T")&(side==b"A"),
                "unknown_T":(act==b"T")&~np.isin(side,[b"B",b"A"]),
                "bid_F":(act==b"F")&(side==b"B"),"ask_F":(act==b"F")&(side==b"A"),
                "bid_A":(act==b"A")&(side==b"B"),"ask_A":(act==b"A")&(side==b"A"),
                "bid_C":(act==b"C")&(side==b"B"),"ask_C":(act==b"C")&(side==b"A"),
                "M_count":(act==b"M")}
            for k,mask in types.items():
                result[f"{name}_{win}_{k}"]=(np.count_nonzero(sel&mask) if k=="M_count" else int(records["size"][sel&mask].sum()))
    return result


def verify(addresses,study,out,dates=SAMPLE_DATES):
    addresses,study=Path(addresses),Path(study)
    check=Checks()
    sources=_sources({"start_date":"2025-10-01","end_exclusive":"2026-05-01"})
    member_info=json.loads((ROOT/"data/derived/full_mbo_v1/run_config.json").read_text())["members"]
    members={r["key"]:r for r in member_info}
    address_meta=json.loads((addresses/"protocol.json").read_text())
    check("upstream_manifest",address_meta["upstream"]==_sha(study/"complete.json"))
    complete=json.loads((addresses/"complete.json").read_text())
    counts={"gates":0,"mirror_equals_trigger":0,"mirror_band_overlaps_trigger":0,
            "mark_band_overlaps_trigger":0,"support_missing":0}
    for dt in address_meta["dates"]:
        if dt>="2026-03-01":
            continue
        table=addresses/"days"/(dt+".parquet")
        check("pre_march_hash",_sha(table)==complete[dt])
        a=pd.read_parquet(table,columns=KEY+["trigger_tick","mirror_tick","mark_tick","trigger_20s_sell_T"])
        p=pd.read_parquet(study/"days"/(dt+".parquet"),columns=KEY)
        p=p[p.gate_ns.ge(0)].reset_index(drop=True)
        check("exact_gate_keys",a[KEY].equals(p) and not a.duplicated(KEY).any())
        check("mirror_equidistant",a.mirror_tick.eq(2*a.mark_tick-a.trigger_tick))
        counts["gates"]+=len(a)
        counts["mirror_equals_trigger"]+=int(a.mirror_tick.eq(a.trigger_tick).sum())
        counts["mirror_band_overlaps_trigger"]+=int((a.mirror_tick-a.trigger_tick).abs().le(2).sum())
        counts["mark_band_overlaps_trigger"]+=int((a.mark_tick-a.trigger_tick).abs().le(2).sum())
        counts["support_missing"]+=int(a.trigger_20s_sell_T.isna().sum())
    sample_meta=[]
    calendar=MarketCalendar()
    for dt in dates:
        if dt>="2026-03-01":
            raise ValueError("Raw address audit restricted to pre-March")
        src=sources[dt]
        capture=src["entry"]
        member=members[capture["member_key"]]
        check("raw_member_identity",address_meta["members"][capture["member_key"]]==member["sha256"])
        native=ROOT/src["market"]/"quotes.parquet"
        bbo=pq.read_table(native,columns=["source_ordinal","available_ns","bid_nano","ask_nano"]).to_pandas()
        ords=bbo.source_ordinal.to_numpy()
        ns=bbo.available_ns.to_numpy()
        check("ordered_ordinal",np.diff(ords)>0)
        check("ordered_publication",np.diff(ns)>=0)
        data=pd.read_parquet(addresses/"days"/(dt+".parquet"))
        p=pd.read_parquet(study/"days"/(dt+".parquet"),columns=KEY+["setup_px","stop_px"])
        data=data.merge(p,on=KEY,validate="one_to_one")
        # Sample distinct timestamps and both sides. Add a high-volume case
        # solely to stress T/F/snapshot accounting, never to select strategy.
        u=data.drop_duplicates("gate_ns")
        witness=pd.concat([u.groupby("side").sample(5,random_state=419),
                           u.nlargest(2,"trigger_20s_buy_T")]).drop_duplicates("gate_ns")
        selected=[]
        for row in witness.itertuples(index=False):
            clock=int(row.gate_ns)
            latest=int(ns.searchsorted(clock,side="right")-1)
            current=int((bbo.bid_nano if row.side==1 else bbo.ask_nano).iloc[latest])
            centers={"mark":round(current/TICK)*TICK,"trigger":round(row.setup_px*10)*TICK,
                     "stop":round(row.stop_px*10)*TICK}
            centers["mirror"]=2*centers["mark"]-centers["trigger"]
            check("addresses",[getattr(row,k+"_tick")==p//TICK for k,p in centers.items()])
            begin=int(ns.searchsorted(clock-60*NS,side="right"))
            start=int(ords[begin-1]+1) if begin else int(capture["first_ordinal"])
            support={}
            for win,h in [("5s",5),("20s",20),("prior",60)]:
                raw=_native(native,clock,calendar,h,1)
                support[win]=raw is not None and raw[0][-1]>=ns[latest]
            selected.append(dict(start=start,stop=int(ords[latest]),clock=clock,centers=centers,
                                 chunks=[],ordinals=[],support=support,row=row))
        prior=0
        closes=records_seen=0
        for block in GlbxZipMboSource(member["archive"],member["member"],block_records=131072):
            ordinal0=prior
            prior+=len(block)
            lo=max(0,int(capture["first_ordinal"])-ordinal0)
            hi=min(len(block),int(capture["last_ordinal"])-ordinal0+1)
            if lo<hi:
                piece=block[lo:hi]
                p,ins,ch=capture["route"]
                route=(piece["publisher_id"]==p)&(piece["instrument_id"]==ins)&(piece["channel_id"]==ch)
                ids=np.flatnonzero(route)+ordinal0+lo
                chosen=piece[route]
                records_seen+=len(chosen)
                last=(chosen["flags"]&128)!=0
                sz=int(np.count_nonzero(last))
                check("actual_flast_ordinals",np.array_equal(ids[last],ords[closes:closes+sz]))
                check("actual_flast_clocks",np.array_equal(chosen["ts_recv"][last],ns[closes:closes+sz]))
                closes+=sz
                for s in selected:
                    ia=ids.searchsorted(s["start"],side="left")
                    ib=ids.searchsorted(s["stop"],side="right")
                    if ib>ia:
                        s["chunks"].append(chosen[ia:ib].copy())
                        s["ordinals"].append(ids[ia:ib])
            if prior>capture["last_ordinal"]:
                break
        check("route_records",records_seen==capture["records"])
        check("source_group_count",closes==len(bbo))
        for s in selected:
            rec=np.concatenate(s["chunks"])
            indices=np.concatenate(s["ordinals"])
            computed=reconstruct(ords,ns,indices,rec,s["clock"],s["centers"])
            for col,value in computed.items():
                actual=getattr(s["row"],col)
                expected=(value if s["support"][col.split("_")[1]] else np.nan)
                ok=actual==expected or (np.isnan(actual) and np.isnan(expected))
                check("native_address_field",ok,dict(date=dt,gate=s["clock"],field=col,actual=str(actual),expected=str(expected)))
            sample_meta.append({"date":dt,"gate_ns":s["clock"],"n_messages":len(indices),"side":s["row"].side})
    report={**check.record(),"control_overlap":counts,"raw_gates":sample_meta,
            "semantics":"Explicit T/F attribution, A/C reported size and M counts; window closes on group publication and uses plus/minus one tick."}
    out.mkdir(parents=True,exist_ok=False)
    (out/"address_verification.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("addresses",type=Path)
    p.add_argument("study",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    result=verify(args.addresses,args.study,args.out)
    print(json.dumps({k:v for k,v in result.items() if k!="raw_gates"},indent=2))
    raise SystemExit(result["status"]!="PASS")
