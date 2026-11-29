"""Build independent origins, frozen entries and matched exit labels on native GC quotes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.amplitude_oracle_v1 import episodes, kernel as entry_kernel
from experiments.amplitude_oracle_v1.run import clock_slots, sha256
from . import kernel

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "amplitude_oracle_v1"
TABLES = ("origins", "entries", "outcomes")


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def policy_table(cfg):
    rows = []
    def add(name, guard, activation, distance, floor, age):
        label, grace, extra = guard
        rows.append(dict(policy_id=len(rows),policy_name=name,stop_mode=label,grace_s=grace,
                         extra_adverse=extra, activation_R=activation, trail_R=distance,
                         breakeven_R=floor, min_age_s=age))
    for guard in cfg["stop_guards"]:
        add(guard[0], guard, -1, 0, None, 0)
    for name, activation, distance, floor in cfg["trail_templates"]:
        for guard in cfg["stop_guards"]:
            for age in cfg["minimum_age_s"]:
                add(f"{name}_{guard[0]}_{age}s",guard,activation,distance,floor,age)
    return pd.DataFrame.from_records(rows)


def snap(value, tick):
    return np.round(np.rint(value / tick) * tick, 8)


def make_entries(o, cfg):
    rows, params = [], []
    tick = cfg["tick"]
    for side in cfg["sides"]:
        edge = o.lower if side == 1 else o.upper
        zone = snap(edge+side*o.width*cfg["zone_fraction"],tick)
        target = snap(edge+side*o.width*cfg["target_fraction"],tick)
        stop = snap(edge-side*o.width*cfg["stop_fraction"],tick)
        outside = snap(edge,tick)-side*tick
        stop = round(min(stop,outside) if side==1 else max(stop,outside),8)
        for mode in cfg["entry_modes"]:
            confirm = max(tick,snap(o.width*cfg["return_fraction"],tick)) if mode == "return" else 0.
            entry_id = o.origin_id*4+len(rows)
            rows.append(dict(origin_id=o.origin_id,entry_id=entry_id,side=side,entry_mode=mode,
                             entry_level=zone,confirm_distance=confirm,target_level=target,
                             stop_level=stop,risk_unit=max(cfg["risk_floor"],o.width*cfg["risk_width_fraction"])))
            params.append([side,zone,confirm,target,stop,cfg["horizon_s"],0,0])
    return rows,np.asarray(params)


def outcome_frame(blocks, cfg):
    f=pd.concat(blocks,ignore_index=True)
    for col in ("status","reason","entry_offset_ns","exit_offset_ns","activation_offset_ns"):
        f[col]=f[col].fillna(-1).astype("int64")
    known = f.status != 2
    complete = f.status == 1
    r=f.risk_unit.round(8)
    for key in ("strict","favorable"):
        rule=cfg[key]
        gain=(f.net.round(8)>=(r*rule["min_net_R"]).round(8)) if key=="strict" else (
            f.net.round(8)>(r*rule["min_net_exclusive_R"]).round(8))
        hit=complete&gain&(f.mae.round(8)<=(r*rule["max_mae_R"]).round(8))&(
            f.giveback.round(8)<=(r*rule["max_giveback_R"]).round(8))
        f[key+"_ok"]=hit.astype("boolean").mask(~known)
    return f


def make_day(date,cfg,policies):
    day=episodes.load_native(date,max_gap_s=cfg["max_gap_s"])
    origins=episodes.make_origins(day,scales_s=(cfg["scale_s"],),stride_s=cfg["stride_s"],
        start_utc=cfg["grid_start"],end_utc=cfg["grid_end"])
    origins["origin_id"]=origins.decision_ns//episodes.NS
    split="train" if date<cfg["selection_start"] else "selection" if date<cfg["evaluation_start"] else "evaluation"
    prior=date in cfg["prior_nine_dates"]
    origins["split"],origins["prior_nine_date"]=split,prior
    origins["lookback_s"],origins["position"]=origins.scale_s,origins.position_frac
    origins["source_eligible"]=origins.eligible
    origins["eligible"] &= origins.width >= cfg["minimum_width"]
    origins.loc[origins.source_eligible & ~origins.eligible,"admission_reason"]="BELOW_MIN_WIDTH"
    clock_slots(origins)
    variants=policies[list(kernel.VARIANT_COLUMNS)].to_numpy(dtype=float)
    changes=np.r_[np.flatnonzero(day.segment[1:]!=day.segment[:-1])+1,len(day.t_ns)]
    entries, outcomes = [], []
    for o in origins[origins.eligible].itertuples(index=False):
        lo=int(o.quote_index)
        seg_end=changes[np.searchsorted(changes,lo,side="right")]
        horizon_ns=int((cfg["horizon_s"]+cfg["entry_ttl_s"]+cfg["max_gap_s"]+1)*episodes.NS)
        hi=min(seg_end,np.searchsorted(day.t_ns,o.decision_ns+horizon_ns,side="right"))
        sl=slice(lo,hi)
        tape=day.t_ns[sl],day.bid[sl],day.ask[sl]
        ent, params=make_entries(o,cfg)
        hard=entry_kernel.run_plans(*tape,int(o.decision_ns),params,cfg["entry_ttl_s"],
                                    cfg["latency_ms"],cfg["fee"],cfg["max_gap_s"])
        for entry,base in zip(ent,hard):
            filled=np.isfinite(base[9]) and base[9]>=0
            status=1 if filled else int(base[0])
            entry.update(entry_status=status,entry_offset_ns=int(base[9]) if filled else -1,
                         entry_price=float(base[7]) if filled else np.nan,
                         entry_reason=-1 if filled else int(base[11]))
            if filled:
                result=kernel.run_exits(*tape,int(o.decision_ns),entry["entry_offset_ns"],entry["side"],
                    entry["entry_price"],entry["target_level"],entry["stop_level"],cfg["horizon_s"],
                    entry["risk_unit"],variants,cfg["latency_ms"],cfg["fee"],cfg["max_gap_s"])
                if not np.allclose(base,result[0,:12],atol=1e-7,rtol=0,equal_nan=True):
                    raise RuntimeError(f"Fixed hard differs for {date}/{entry['entry_id']}: {base} vs {result[0,:12]}")
            else:
                result=np.full((len(policies),len(kernel.RESULT_COLUMNS)),np.nan)
                result[:,:12]=base
            frame=pd.DataFrame(result,columns=kernel.RESULT_COLUMNS)
            frame["policy_id"]=policies.policy_id.to_numpy()
            frame["origin_id"],frame["entry_id"]=o.origin_id,entry["entry_id"]
            frame["risk_unit"]=entry["risk_unit"]
            outcomes.append(frame)
        entries.extend(ent)
    if not entries:
        return origins,None,None,day
    entries=pd.DataFrame.from_records(entries)
    outcomes=outcome_frame(outcomes,cfg)
    for frame in (entries,outcomes):
        frame["date"],frame["split"],frame["prior_nine_date"]=date,split,prior
    return origins,entries,outcomes,day


def checkpoint(args):
    date,cfg,policies,folder=args
    target=folder/date
    if (target/"receipt.json").is_file():
        r=json.loads((target/"receipt.json").read_text())
        if any(sha256(target/n)!=v for n,v in r["tables_sha256"].items()):
            raise RuntimeError(f"Checkpoint integrity failure on {date}")
        return r
    temp=Path(tempfile.mkdtemp(prefix=f".{date}-",dir=folder))
    origins,entries,outcomes,day=make_day(date,cfg,policies)
    r=dict(date=date,symbol=day.symbol,source=day.source,source_sha256=day.source_sha256,
           origins=len(origins),eligible=int(origins.eligible.sum()),entries=0 if entries is None else len(entries),
           outcomes=0 if outcomes is None else len(outcomes),tables_sha256={})
    # The origin permission mask and native BBO are distinct source payloads.
    src=episodes._development_catalog()[date]
    r["feature_source"]=str(episodes.ROOT/src["features"]/"features.parquet")
    r["feature_sha256"]=src["feature_sha256"]
    for name,frame in zip(TABLES,(origins,entries,outcomes)):
        if frame is not None:
            p=temp/(name+".parquet")
            frame.to_parquet(p,index=False,compression="zstd")
            r["tables_sha256"][p.name]=sha256(p)
    write_json(temp/"receipt.json",r)
    temp.rename(target)
    return r


def consolidate(run,dates,name):
    tmp=run/(name+".partial.parquet")
    writer=None
    try:
        for d in dates:
            path=run/"days"/d/(name+".parquet")
            if path.exists():
                t=pq.ParquetFile(path).read()
                if writer is None:
                    writer=pq.ParquetWriter(tmp,t.schema,compression="zstd")
                writer.write_table(t)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError(f"No eligible rows in {name}")
    os.replace(tmp,run/(name+".parquet"))


def build(out,workers):
    cfg=json.loads((HERE/"config.json").read_text())
    dates=[d for d in episodes.development_days() if cfg["start_date"]<=d<cfg["end_exclusive"]]
    identity={str(p.relative_to(HERE.parents[1])):sha256(p) for p in
              (HERE/"build.py",HERE/"config.json",HERE/"kernel.py",PARENT/"episodes.py",PARENT/"kernel.py",PARENT/"run.py")}
    protocol=dict(dates=dates,config=cfg,source_code=identity)
    out.mkdir(parents=True,exist_ok=True)
    p=out/"protocol.json"
    if p.exists() and json.loads(p.read_text())!=protocol:
        raise ValueError("Directory has a different protocol or source snapshot; select a new run")
    write_json(p,protocol)
    write_json(out/"config.json",cfg)
    (out/"days").mkdir(exist_ok=True)
    policies=policy_table(cfg)
    policies.to_parquet(out/"policies.parquet",index=False)
    args=[(d,cfg,policies,out/"days") for d in dates]
    records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(checkpoint,args,chunksize=1):
            records.append(record)
            print(record["date"],record["eligible"],record["entries"],record["outcomes"],flush=True)
    for name in TABLES:
        consolidate(out,dates,name)
    hashes={n:sha256(out/n) for n in [*(f"{t}.parquet" for t in TABLES),"policies.parquet","protocol.json","config.json"]}
    receipt=dict(status="OUTCOMES_BUILT",dates=dates,days=records,sha256=hashes,
                 completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(out/"receipt.json",receipt)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    build(args.out.resolve(),args.workers)
