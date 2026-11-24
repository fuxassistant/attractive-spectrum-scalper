"""Rebuild every range, order, fill and stop on native quote sign-block paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

from numba import njit
import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1 import episodes, kernel as entry
from experiments.amplitude_oracle_v1.run import sha256
from . import kernel

HERE=Path(__file__).resolve().parent
NS=entry.NS


def seeded(*labels):
    key=":".join(str(v) for v in labels)
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little"))


@njit(cache=True)
def transform(t,bid_ticks,ask_ticks,segment,block_ns,signs):
    """No rounding or clipping after projection. Midpoints are integral half ticks."""
    b=bid_ticks.copy(); a=ask_ticks.copy()
    first_block=t[0]//block_ns
    prior=0
    projected=0
    for i in range(len(t)):
        if segment[i]<0:
            continue
        mid=int(bid_ticks[i])+int(ask_ticks[i])
        spread=int(ask_ticks[i])-int(bid_ticks[i])
        if i==0 or segment[i]!=segment[i-1]:
            projected=mid
        else:
            projected+=(mid-prior)*signs[t[i]//block_ns-first_block]
        if (projected-spread)%2!=0:
            raise ValueError("Projection changed parity of quote ticks")
        b[i]=(projected-spread)//2
        a[i]=(projected+spread)//2
        if b[i]<=0 or a[i]<=b[i]:
            raise ValueError("Projection generated an invalid quote")
        prior=mid
    return b,a


def quote_ticks(day):
    valid=day.segment>=0
    def ticked(values):
        result=np.rint(np.where(valid,values,0.)*10).astype(np.int64)
        if np.any(np.abs(result[valid]/10.-values[valid])>1e-8):
            raise ValueError("GC quotes off native tick lattice")
        return result
    return ticked(day.bid),ticked(day.ask)


def projected_day(day,bt,at,block,seed):
    block_ns=block*NS
    blocks=int(day.t_ns[-1]//block_ns-day.t_ns[0]//block_ns+1)
    signs=seeded("block-sign-v1",day.date,block,seed).choice(np.array([-1,1],dtype=np.int8),size=blocks)
    b,a=transform(day.t_ns,bt,at,day.segment,block_ns,signs)
    bid=b/10.
    ask=a/10.
    invalid=day.segment<0
    bid[invalid]=day.bid[invalid]
    ask[invalid]=day.ask[invalid]
    digest=hashlib.sha256()
    digest.update(b)
    digest.update(a)
    return replace(day,bid=bid,ask=ask),digest.hexdigest()


def native_params(o,cfg):
    side=1 if o.position_frac<=.5 else -1
    edge=o.lower if side==1 else o.upper
    def snap(value):
        return round(float(np.rint(value/cfg["tick"]))*cfg["tick"],8)
    price=snap(edge+side*cfg["edge_fraction"]*o.width)
    guard=round(snap(edge)-side*cfg["tick"],8)
    stop=snap(edge-side*o.width*cfg["stop_fraction"])
    stop=min(stop,guard) if side==1 else max(stop,guard)
    plans=[]
    for mode in cfg["entry_modes"]:
        confirm=0. if mode=="touch" else max(cfg["tick"],snap(o.width*cfg["reclaim_fraction"]))
        for target in cfg["target_fractions"]:
            plans.append([side,price,confirm,snap(edge+side*o.width*target),stop,cfg["hold_s"],0,0])
    return np.asarray(plans,dtype=float)


def organize(day,world,cfg,start=None,end=None,stride=None):
    x=episodes.make_origins(day,(cfg["lookback_s"],),stride or cfg["grid_s"],start or cfg["start"],end or cfg["end"])
    x["world"]=world
    x["eligible"] &= x.width.ge(cfg["minimum_width"])
    x.loc[~x.eligible & x.admission_reason.eq("OK"),"admission_reason"]="BELOW_MIN_WIDTH"
    bounds=np.r_[np.flatnonzero(np.diff(day.segment))+1,len(day.segment)]
    management=cfg["management"]
    variants=np.asarray([[0,0,*v[1:]] for v in management],dtype=float)
    names=[v[0] for v in management]
    rows=[]
    for o in x.loc[x.eligible].itertuples(index=False):
        i=o.quote_index
        end_i=bounds[np.searchsorted(bounds,i,side="right")]
        hi=min(end_i,np.searchsorted(day.t_ns,o.decision_ns+(cfg["hold_s"]+cfg["entry_ttl_s"]+6)*NS,side="right"))
        tape=(day.t_ns[i:hi],day.bid[i:hi],day.ask[i:hi])
        risk=max(cfg["risk_floor"],o.width*cfg["risk_fraction"])
        ps=native_params(o,cfg)
        for latency in cfg["latencies_ms"]:
            hard=entry.run_plans(*tape,int(o.decision_ns),ps,cfg["entry_ttl_s"],latency,cfg["fee"],cfg["max_gap_s"])
            for j,(p,base) in enumerate(zip(ps,hard)):
                status=int(base[0]); reason=int(base[11])
                row=dict(date=day.date,world=world,origin_ns=o.decision_ns,latency=latency,
                         mode=cfg["entry_modes"][j//len(cfg["target_fractions"])],
                         target_fraction=cfg["target_fractions"][j%len(cfg["target_fractions"])],
                         side=int(p[0]),entry_level=p[1],confirm=p[2],target_px=p[3],stop_px=p[4],
                         risk=risk,entry_offset=int(base[9]) if np.isfinite(base[9]) else -1,
                         entry_price=base[7],entry_status=1 if np.isfinite(base[9]) else status)
                if np.isfinite(base[9]):
                    exits=kernel.run_exits(*tape,int(o.decision_ns),int(base[9]),int(p[0]),base[7],p[3],p[4],
                                           cfg["hold_s"],risk,variants,latency,cfg["fee"],cfg["max_gap_s"],cfg["tick"])
                    if not np.allclose(exits[0,:12],base,rtol=0,atol=1e-8,equal_nan=True):
                        raise ValueError("Paired hard exit no longer equals baseline")
                else:
                    exits=None
                for k,name in enumerate(names):
                    y=base if exits is None else exits[k]
                    row["net_"+name]=0. if y[0] in (0,3) else y[3]
                    row["status_"+name]=int(y[0])
                    row["reason_"+name]=int(y[11])
                    row["exit_off_"+name]=int(y[10]) if np.isfinite(y[10]) else -1
                    row["exit_px_"+name]=y[8]
                    row["mae_"+name]=y[4]
                    row["dd_"+name]=y[6]
                    if k:
                        row["activation_off_"+name]=int(y[13]) if exits is not None and np.isfinite(y[13]) else -1
                rows.append(row)
    return x,pd.DataFrame.from_records(rows)


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")


def day_job(args):
    date,folder,cfg=args
    dest=folder/date
    if (dest/"receipt.json").is_file():
        rec=json.loads((dest/"receipt.json").read_text())
        if any(sha256(dest/n)!=h for n,h in rec["sha256"].items()):
            raise ValueError("Damaged checkpoint "+date)
        return rec
    day=episodes.load_native(date,cfg["max_gap_s"])
    bt,at=quote_ticks(day)
    world_list=[("real",None,None)]+[(f"b{b:03d}_s{s:03d}",b,s) for b in cfg["block_seconds"] for s in cfg["seeds"]]
    xs=[]; ys=[]; paths={}
    for name,b,s in world_list:
        if name=="real":
            synthetic=day
        else:
            synthetic,paths[name]=projected_day(day,bt,at,b,s)
        x,y=organize(synthetic,name,cfg)
        xs.append(x)
        if not y.empty:
            ys.append(y)
    temp=Path(tempfile.mkdtemp(prefix=f".{date}-",dir=folder))
    tables={}
    for name,frames in (("origins",xs),("exits",ys)):
        if frames:
            p=temp/(name+".parquet")
            pd.concat(frames,ignore_index=True).to_parquet(p,index=False,compression="zstd")
            tables[p.name]=sha256(p)
    rec=dict(date=date,source=day.source,quote_sha256=day.source_sha256,
             admission_sha256=episodes._development_catalog()[date]["feature_sha256"],
             segment_count=int(len(np.unique(day.segment[day.segment>=0]))),
             valid_rows=int(sum(day.segment>=0)),origins=sum(map(len,xs)),exits=sum(map(len,ys)),
             projected_integer_bid_ask_sha256=paths,sha256=tables)
    write_json(temp/"receipt.json",rec)
    temp.rename(dest)
    return rec


def build(out,workers):
    cfg=json.loads((HERE/"quote_null_protocol.json").read_text())
    dates=[d for d in episodes.development_days() if "2025-10-01"<=d<"2026-05-01"]
    sources=["quote_null_data.py","quote_null_protocol.json","kernel.py","../amplitude_oracle_v1/kernel.py",
             "../amplitude_oracle_v1/episodes.py"]
    protocol=dict(config=cfg,dates=dates,source_code={f:sha256(HERE/f) for f in sources})
    out.mkdir(parents=True,exist_ok=True)
    p=out/"protocol.json"
    if p.exists() and json.loads(p.read_text())!=protocol:
        raise ValueError("Existing run identity differs")
    write_json(p,protocol)
    days=out/"days"
    days.mkdir(exist_ok=True)
    receipts=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rec in pool.map(day_job,[(date,days,cfg) for date in dates],chunksize=1):
            receipts.append(rec)
            if len(receipts)%5==0 or len(receipts)==len(dates):
                print(len(receipts),len(dates),rec["date"],flush=True)
    write_json(out/"receipt.json",dict(status="COMPLETE",days=receipts,origins=sum(r["origins"] for r in receipts),
                                      exits=sum(r["exits"] for r in receipts),protocol_sha256=sha256(p)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if not 1<=args.workers<=2:
        raise ValueError("Shared-workstation budget is 1–2 workers")
    build(args.out,args.workers)
