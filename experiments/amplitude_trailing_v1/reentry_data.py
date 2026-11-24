"""Paired, mutually exclusive second-entry labels after one common first exit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1 import episodes, kernel
from experiments.amplitude_oracle_v1.run import sha256
from .profit_data import source_flow, flow_at, strip

HERE = Path(__file__).resolve().parent
NS = kernel.NS
FIELDS = ("status","reason","entry_ns","exit_ns","entry_price","exit_price","hold_s",
          "net","mae","mfe","giveback")
FLOW_FIELDS = ("book_imb","flow_5","flow_30","flow_activity","flow_unknown","book_depth",
               "book_size","book_add","book_remove","book_matched")


def duration(date, index, cfg):
    block, slot = divmod(index, 3)
    scores = [(hashlib.sha256(f"reentry:{date}:{block}:{d}".encode()).digest(), d)
              for d in cfg["game_seconds"]]
    return sorted(scores)[slot][1]


def plan_for(side, reclaim, lower, upper, hold, cfg):
    width = upper-lower
    edge = lower if side == 1 else upper
    tick = cfg["tick"]
    def snap(x):
        return round(np.rint(x/tick)*tick,8)
    entry = snap(edge+side*width*cfg["entry_fraction"])
    target = snap(edge+side*width*cfg["target_fraction"])
    stop = snap(edge-side*width*cfg["stop_fraction"])
    guard = round(snap(edge)-side*tick,8)
    stop = min(guard,stop) if side == 1 else max(guard,stop)
    distance = max(tick,snap(width*cfg["reclaim_fraction"])) if reclaim else 0.
    return np.array([side,entry,distance,target,stop,hold,0.,0.],dtype=float)


def inactive(status, reason):
    return dict(status=status,reason=reason,entry_ns=-1,exit_ns=-1,entry_price=np.nan,
                exit_price=np.nan,hold_s=np.nan,net=0. if status in ("NO_ENTRY","MISSED","CANCEL") else np.nan,
                mae=np.nan,mfe=np.nan,giveback=np.nan)


def attempt(tape, arm, end, ttl_s, plan, latency_ms, fee, gap_s):
    """Order is eligible at arm; observe only that contiguous native segment."""
    t,bid,ask = tape
    i = t.searchsorted(arm,"right")-1
    if i < 0 or arm > t[-1] or arm-t[i] > gap_s*NS:
        return inactive("UNKNOWN","NO_ANCHOR")
    ttl = min(round(ttl_s*NS),end-arm)
    latency=round(latency_ms*1e6)
    if ttl <= latency:
        return inactive("MISSED","NO_HOLD_TIME")
    status,reason,i,arrival=kernel._entry(t,bid,ask,int(i),arm,plan,ttl,latency,round(gap_s*NS))
    if status != 1:
        return inactive(kernel.STATUS_NAMES[status],kernel.REASON_NAMES[reason])
    if arrival >= end:
        return inactive("MISSED","NO_HOLD_TIME")
    live=plan.copy()
    live[5]=min(live[5],(end-arrival)/NS)
    row=np.full(len(kernel.RESULT_COLUMNS),np.nan)
    kernel._position(t,bid,ask,i,arrival,arm,live,latency,fee,round(gap_s*NS),row)
    result=inactive(kernel.STATUS_NAMES[int(row[0])],kernel.REASON_NAMES[int(row[11])])
    result.update(entry_ns=arrival,exit_ns=arm+int(row[10]) if np.isfinite(row[10]) else -1,
                  entry_price=row[7],exit_price=row[8],hold_s=row[2],net=row[3],
                  mae=row[4],mfe=row[5],giveback=row[6])
    return result


def gate_admission(day, gate, epoch):
    idx=day.admission_ns.searchsorted(gate,"right")-1
    if idx<0 or gate-day.admission_ns[idx]>2*NS or day.admission_epoch[idx]!=epoch:
        return "GATE_ADMISSION_UNKNOWN"
    return "READY" if day.admission_ok[idx] else "GATE_ADMISSION_DISABLED"


def prefixed(row,prefix):
    return {prefix+k:v for k,v in row.items()}


def day_job(args):
    date,dest,cfg=args
    folder=dest/date
    if (folder/"receipt.json").is_file():
        saved=json.loads((folder/"receipt.json").read_text())
        if all(sha256(folder/name)==digest for name,digest in saved["tables"].items()):
            return saved
        raise ValueError(f"Damaged day checkpoint {date}")
    day=episodes.load_native(date,cfg["max_gap_s"])
    flow=source_flow(date)
    origins=episodes.make_origins(day,(cfg["lookback_s"],),cfg["grid_s"],cfg["grid_start"],cfg["grid_end"])
    breaks=np.r_[0,np.flatnonzero(day.segment[:-1]!=day.segment[1:])+1,len(day.t_ns)]
    states,choices=[],[]
    for rank,o in enumerate(origins.itertuples(index=False)):
        origin=int(o.decision_ns)
        game_s=duration(date,rank,cfg)
        deadline=origin+game_s*NS
        st=dict(date=date,origin_ns=origin,game_s=game_s,lower=o.lower,upper=o.upper,width=o.width,
                origin_position=o.position_frac,origin_spread=o.spread,iterations=o.iterations,
                center_crossings=o.center_crossings,width_change=o.width_change_frac,
                center_shift=o.center_shift_frac,outside=o.outside_fraction,path_eff=o.path_efficiency,
                origin_reason=o.admission_reason,gate_reason="NO_FIRST",gate_ns=-1,first_side=0,
                ny_local_second=o.ny_local_second,london_local_second=o.london_local_second)
        states.append(st)
        st.update(prefixed(inactive("NOT_ARMED",o.admission_reason),"first_"))
        if not o.eligible or o.width<cfg["minimum_width"]:
            if o.eligible:
                st["origin_reason"]=st["first_reason"]="BELOW_MIN_WIDTH"
            continue
        j=breaks.searchsorted(o.quote_index,"right")-1
        tape=tuple(arr[breaks[j]:breaks[j+1]] for arr in (day.t_ns,day.bid,day.ask))
        side=1 if o.position_frac<=.5 else -1
        first_plan=plan_for(side,True,o.lower,o.upper,
                            min(cfg["first_hold_s"],game_s*cfg["first_hold_game_fraction"]),cfg)
        risk=max(cfg["risk_floor"],o.width*cfg["risk_fraction"])
        st.update(first_side=side,risk=risk)
        first=attempt(tape,origin,deadline,cfg["first_ttl_s"],first_plan,cfg["latency_ms"],
                      cfg["fee"],cfg["max_gap_s"])
        st.update(prefixed(first,"first_"))
        if first["status"]!="COMPLETE":
            continue
        gate=int(first["exit_ns"]+round(cfg["cooldown_s"]*NS))
        if gate>=deadline-round(cfg["latency_ms"]*1e6):
            st["gate_reason"]="GAME_END"
            continue
        qi=tape[0].searchsorted(gate,"right")-1
        if qi<0 or gate>tape[0][-1] or gate-tape[0][qi]>cfg["max_gap_s"]*NS:
            st["gate_reason"]="GATE_UNSUPPORTED"
            continue
        epoch=day.epoch[o.quote_index]
        st["gate_reason"]=gate_admission(day,gate,epoch)
        if st["gate_reason"]!="READY":
            continue
        mid=(tape[1][qi]+tape[2][qi])/2
        flow_ix=flow[0].searchsorted(gate,"right")-1
        published=int(flow[0][flow_ix]) if flow_ix>=0 else -1
        st.update(gate_ns=gate,remaining_s=(deadline-gate)/NS,first_entry_wait=(first["entry_ns"]-origin)/NS,
                  gate_pos=(mid-o.lower)/o.width,gate_signed_pos=side*((mid-o.lower)/o.width-.5),
                  gate_quote_ns=int(tape[0][qi]),flow_publication_ns=published,
                  flow_age_s=(gate-published)/NS if published>=0 else np.nan,
                  first_net_r=first["net"]/risk,first_mae_r=first["mae"]/risk,
                  first_mfe_r=first["mfe"]/risk,first_giveback_r=first["giveback"]/risk,
                  first_stopped=int(first["reason"]=="HARD_STOP"),
                  first_target=int(first["reason"]=="TARGET"))
        st.update(strip(gate,breaks[j],day,side,risk))
        st.update(flow_at(gate,epoch,side,flow))
        st["flow_known"] = int(np.isfinite(st["flow_5"]))
        st["book_known"] = int(np.isfinite(st["book_depth"]))
        for action in cfg["actions"]:
            second_side=side if action.startswith("SAME") else -side
            second=plan_for(second_side,action.endswith("RECLAIM"),o.lower,o.upper,game_s,cfg)
            result=dict(date=date,origin_ns=origin,gate_ns=gate,action=action,
                        second_side=0 if action=="CANCEL" else second_side)
            for prefix,lat,fee in [("",cfg["latency_ms"],cfg["fee"]),
                                   ("stress_",cfg["stress_latency_ms"],cfg["stress_fee"])]:
                outcome=(inactive("CANCEL","CANCEL") if action=="CANCEL" else
                         attempt(tape,gate,deadline,cfg["second_ttl_s"],second,lat,fee,cfg["max_gap_s"]))
                result.update(prefixed(outcome,prefix))
            choices.append(result)
    temp=Path(tempfile.mkdtemp(prefix=f".{date}-",dir=dest))
    tables={}
    for name,rows in (("states",states),("choices",choices)):
        if rows:
            path=temp/(name+".parquet")
            pd.DataFrame.from_records(rows).to_parquet(path,index=False,compression="zstd")
            tables[path.name]=sha256(path)
    catalog=episodes._development_catalog()[date]
    receipt=dict(date=date,source=day.source,quote_sha256=day.source_sha256,
                 feature_sha256=catalog["feature_sha256"],origins=len(states),choices=len(choices),
                 tables=tables)
    (temp/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    temp.rename(folder)
    return receipt


def build(out,workers):
    cfg=json.loads((HERE/"reentry_protocol.json").read_text())
    dates=[d for d in episodes.development_days() if cfg["start_date"]<=d<cfg["end_exclusive"]]
    code=["reentry_data.py","reentry_protocol.json","profit_data.py","../amplitude_oracle_v1/kernel.py",
          "../amplitude_oracle_v1/episodes.py"]
    protocol=dict(config=cfg,dates=dates,source_code={n:sha256(HERE/n) for n in code})
    out.mkdir(parents=True,exist_ok=True)
    protocol_path=out/"protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise ValueError("Protocol changed; new output directory required")
    protocol_path.write_text(json.dumps(protocol,indent=2),encoding="utf8")
    days=out/"days"
    days.mkdir(exist_ok=True)
    records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(day_job,[(d,days,cfg) for d in dates]):
            records.append(record)
            if len(records)%10==0 or len(records)==len(dates):
                print(len(records),len(dates),record["date"],flush=True)
    for table in ("states","choices"):
        frames=[pd.read_parquet(days/d/(table+".parquet")) for d in dates if (days/d/(table+".parquet")).is_file()]
        pd.concat(frames,ignore_index=True).to_parquet(out/(table+".parquet"),index=False,compression="zstd")
    receipt=dict(status="COMPLETE",records=records,sha256={n:sha256(out/n) for n in
                                                          ("protocol.json","states.parquet","choices.parquet")})
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    build(args.out,args.workers)
