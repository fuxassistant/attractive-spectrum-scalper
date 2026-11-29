"""Native GC replay after a paid parent exit. Prices and cash are USD per ounce."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path

from numba import njit
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.poi_route_risk.prepare import ROOT, NS, clock


OUT = Path("research_results/poi_exit_reentry")
HORIZONS = (5, 15, 30, 60)
RATIOS = (1, 2, 4)
LATENCY_NS = 100_000_000
SOURCE_COLUMNS = ["available_ns","bid_nano","ask_nano","bid_size","ask_size","valid","epoch"]
ORIGIN_COLUMNS = ["origin_id","date","symbol","decision_ns","exit_ns","exit_px","entry_ns",
                  "entry_px","side","parent_cash","g_risk","width","planned_risk"]


@dataclass
class Tape:
    t: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray
    group: np.ndarray
    ends: np.ndarray = field(init=False)
    changes: np.ndarray = field(init=False)

    def __post_init__(self):
        self.ends = np.r_[np.flatnonzero(self.group[1:]!=self.group[:-1])+1,len(self.t)]
        self.changes = np.r_[0,np.flatnonzero((self.bid[1:]!=self.bid[:-1])|
                                              (self.ask[1:]!=self.ask[:-1]))+1]

    def at(self, ns, price, side, label):
        i = self.t.searchsorted(ns)
        if (i>=len(self.t) or self.t[i]!=ns or self.group[i]<0 or
                (self.bid if side==1 else self.ask)[i]!=round(price*NS)):
            raise ValueError(f"{label} fill differs from native tape: t={ns}, side={side}, price={price}")
        return i


def load_native(path, first_ns, last_ns):
    # Time row-group predicate avoids reading the unused two-thirds of each day.
    q = pq.read_table(path,columns=SOURCE_COLUMNS,use_threads=False,
                      filters=[("available_ns",">=",int(first_ns)),("available_ns","<=",int(last_ns))])
    t,b,a,bs,az,valid,epoch = (q[c].to_numpy() for c in SOURCE_COLUMNS)
    if not len(t) or np.any(t[1:]<t[:-1]):
        raise ValueError(f"Empty or unordered quote support in {path}")
    valid = valid & (a>b) & (b>0) & (bs>=1) & (az>=1)
    if np.any(t[1:]==t[:-1]):
        first = np.r_[0,np.flatnonzero(t[1:]!=t[:-1])+1]
        last = np.r_[first[1:]-1,len(t)-1]
        valid = np.logical_and.reduceat(valid,first) & (epoch[first]==epoch[last])
        t,b,a,bs,az,epoch = (x[last] for x in (t,b,a,bs,az,epoch))
    breaks = np.r_[True,(np.diff(t)>15*NS)|(epoch[1:]!=epoch[:-1])|~valid[1:]|~valid[:-1]]
    group = breaks.cumsum(dtype="int32")
    group[~valid] = -1
    return Tape(t,b,a,bs,az,group)


@njit(cache=True)
def _scan(prices, changes, lo, hi, side, anchor, risk, parent_risk):
    """Include both actual endpoints. Scan distinct prices in native order, nano-USD."""
    best,loss,dd = 0,0,0
    first_up = np.full(6,-1,np.int64)
    first_down = np.full(2,-1,np.int64)
    left = np.searchsorted(changes,lo,side="right")
    right = np.searchsorted(changes,hi,side="right")
    for k in range(left-1,right):
        j = lo if k==left-1 else changes[k]
        value = (prices[j]-anchor)*side
        best,loss = max(best,value),max(loss,-value)
        dd = max(dd,best-value)
        if risk:
            for block in range(2):
                unit = risk if block==0 else parent_risk
                if first_down[block]<0 and value<=-unit:
                    first_down[block]=j
                for power in range(3):
                    idx=block*3+power
                    if first_up[idx]<0 and value>=unit*(1<<power):
                        first_up[idx]=j
    return best/NS,loss/NS,dd/NS,first_up,first_down


def _window(tape, at, end, due, session_end):
    """Return actual timer fill or -1, last pre-deadline mark and observation reason."""
    t=tape.t
    scheduled=min(due,session_end)
    timer=int(t.searchsorted(scheduled))
    last=min(timer,end)-1
    if due>=session_end:
        return -1,last,"session_end",False
    if timer>=end:
        return -1,last,"segment_end",False
    if t[timer]>=session_end:
        return -1,last,"session_end",False
    if t[timer]-due>NS:
        return -1,last,"timer_wait",True
    return timer,last,"complete",True


def _metric(record, prefix, state):
    for name,value in zip(("mfe","mae","dd"),state[:3]):
        record[prefix+name]=value


def _brackets(record,tape,mark,mark_size,changes,arrival,end,due,timer,session_end,
              observed,side,paid,up,down):
    t=tape.t
    stats={}
    for k,ratio in enumerate(RATIOS):
        suffix=f"_{ratio}r"
        for block,prefix in ((0,""),(1,"parent_")):
            gain,loss=up[k+block*3],down[block]
            # Adverse first if a feed ever makes the two barriers observationally simultaneous.
            record[prefix+"clean"+suffix]=(float(gain>=0 and (loss<0 or gain<loss))
                                          if gain>=0 or loss>=0 or observed else np.nan)
        target,stop=up[k],down[0]
        hit=stop if stop>=0 and (target<0 or stop<=target) else target
        kind="unknown"
        index=-1
        if hit>=0 and t[hit]+LATENCY_NS<due:
            j=int(t.searchsorted(t[hit]+LATENCY_NS))
            if j<end and t[j]<session_end and t[j]-t[hit]<=NS:
                index=j
                kind="stop" if hit==stop else "target"
        elif timer>=0:
            kind,index="timer",timer
        if index>=0:
            if index not in stats:
                stats[index]=_scan(mark,changes,arrival,index,side,paid,0,0)
            _,mae,dd=stats[index][:3]
        record["bracket_kind"+suffix]=kind
        record["bracket_cash"+suffix]=(mark[index]-paid)*side/NS if index>=0 else np.nan
        record["bracket_exit_ns"+suffix]=int(t[index]) if index>=0 else -1
        record["bracket_exit_px"+suffix]=mark[index]/NS if index>=0 else np.nan
        record["bracket_exit_size"+suffix]=int(mark_size[index]) if index>=0 else -1
        record["bracket_mae"+suffix]=mae if index>=0 else np.nan
        record["bracket_dd"+suffix]=dd if index>=0 else np.nan


def replay_origin(tape,exit_ns,exit_px,side,risk,parent_risk,session_end,horizons=HORIZONS):
    t=tape.t
    at=tape.at(exit_ns,exit_px,side,"parent exit")
    end=int(tape.ends[tape.ends.searchsorted(at,side="right")])
    end=min(end,int(t.searchsorted(session_end)))
    arrival=int(t.searchsorted(exit_ns+LATENCY_NS))
    entered=arrival<end and t[arrival]-exit_ns<=NS
    old_price,old_size=(tape.bid,tape.bid_size) if side>0 else (tape.ask,tape.ask_size)
    basis=old_price[at]
    if side not in (-1,1) or not np.isfinite(risk) or min(risk,parent_risk)<=0 or at>=end:
        raise ValueError("Invalid risk/side or parent exit outside session")
    ri,pri=round(risk*NS),round(parent_risk*NS)
    empty=(np.nan,np.nan,np.nan)
    prefix=(_scan(old_price,tape.changes,at,arrival,side,basis,0,0) if entered else empty)
    result=[]
    for horizon in horizons:
        due=int(exit_ns+horizon*60*NS)
        timer,last,reason,observed=_window(tape,at,end,due,session_end)
        base=dict(horizon_min=horizon,risk=risk,parent_risk=parent_risk,deadline_ns=due,
                  support_reason=reason, fresh_entry_reason="filled" if entered else "unobserved",
                  prior_exit_ns=int(exit_ns),prior_exit_px=exit_px,parent_exit_size=int(old_size[at]),
                  parent_mark_at_reentry=old_price[arrival]/NS if entered else np.nan,
                  parent_size_at_reentry=int(old_size[arrival]) if entered else -1,
                  held_terminal=(old_price[timer]-basis)*side/NS if timer>=0 else np.nan)
        _metric(base,"pre_fill_held_",prefix)
        _metric(base,"held_",_scan(old_price,tape.changes,at,timer,side,basis,0,0) if timer>=0 else empty)
        for direction,new_side in (("same",side),("opposite",-side)):
            if new_side==1:
                opening,mark,opening_size,mark_size=tape.ask,tape.bid,tape.ask_size,tape.bid_size
            else:
                opening,mark,opening_size,mark_size=tape.bid,tape.ask,tape.bid_size,tape.ask_size
            paid=opening[arrival] if entered else 0
            terminal=entered and timer>=0
            record=dict(base,direction=direction,side=new_side,
                        entry_ns=int(t[arrival]) if entered else -1,entry_px=paid/NS if entered else np.nan,
                        entry_size=int(opening_size[arrival]) if entered else -1,
                        terminal_ns=int(t[timer]) if terminal else -1,
                        terminal_px=mark[timer]/NS if terminal else np.nan,
                        terminal_size=int(mark_size[timer]) if terminal else -1,
                        terminal_cash=(mark[timer]-paid)*new_side/NS if terminal else np.nan)
            _metric(record,"",_scan(mark,tape.changes,arrival,timer,new_side,paid,0,0) if terminal else empty)
            if entered and arrival<=last:
                _,_,_,up,down=_scan(mark,tape.changes,arrival,last,new_side,paid,ri,pri)
            else:
                up,down=np.full(6,-1),np.full(2,-1)
            _brackets(record,tape,mark,mark_size,tape.changes,arrival,end,due,timer if entered else -1,
                      session_end,observed and entered,new_side,paid,up,down)
            result.append(record)
    return result


def _replay_day(task):
    quote_path,origins,folder=task
    date=origins.date.iloc[0]
    session_end=clock(date,"17:00","America/New_York")
    first=int(min(origins.entry_ns.min(),origins.exit_ns.min()))
    last=int(min(origins.exit_ns.max()+max(HORIZONS)*60*NS+16*NS,session_end))
    tape=load_native(quote_path,first,last)
    rows=[]
    for o in origins.itertuples(index=False):
        tape.at(o.entry_ns,o.entry_px,-o.side,"parent entry")
        if (abs(o.parent_cash-o.side*(o.exit_px-o.entry_px))>1e-7 or
                abs(o.planned_risk-o.width*o.g_risk)>1e-7):
            raise ValueError(f"Parent economic or risk mismatch at {o.origin_id}")
        for row in replay_origin(tape,o.exit_ns,o.exit_px,o.side,o.g_risk,o.planned_risk,session_end):
            row["origin_id"]=o.origin_id
            rows.append(row)
    frame=pd.DataFrame(rows)
    output=folder/(date+".parquet")
    tmp=output.with_suffix(".tmp")
    frame.to_parquet(tmp,index=False,compression="zstd")
    os.replace(tmp,output)
    return dict(date=date,origins=len(origins),rows=len(frame),native_quotes_read=len(tape.t),
                source=str(quote_path),parent_entry_and_exit_pairs_verified=len(origins))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def build(root=OUT,workers=2):
    origins_file=root/"origins.parquet"
    origins=pd.read_parquet(origins_file,columns=ORIGIN_COLUMNS)
    if origins.origin_id.duplicated().any() or origins.empty:
        raise ValueError("Origins must be nonempty and uniquely keyed")
    catalog=json.loads((ROOT/"training_catalog.json").read_text())["captures"]
    sources={(r["date"],r["symbol"]):r["key"] for r in catalog if r["eligible"]}
    shard=root/"replay_days"
    shard.mkdir(parents=True,exist_ok=True)
    tasks=[(ROOT/"market"/sources[key]/"quotes.parquet",group,shard)
           for key,group in origins.groupby(["date","symbol"],sort=True)]
    if len(tasks)!=origins.date.nunique():
        raise ValueError("Two admitted contracts on the same source day")
    receipts=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,rec in enumerate(pool.map(_replay_day,tasks)):
            receipts.append(rec)
            if i%20==0 or i+1==len(tasks):
                print(f"Native replay {i+1}/{len(tasks)}",flush=True)
    # Stream dated row groups to avoid co-resident in-memory annual tapes.
    path=root/"replay.parquet"
    temp=path.with_suffix(".tmp")
    writer=None
    try:
        for row in receipts:
            piece=pq.read_table(shard/(row["date"]+".parquet"))
            if writer is None:
                writer=pq.ParquetWriter(temp,piece.schema,compression="zstd")
            writer.write_table(piece)
    finally:
        if writer is not None:
            writer.close()
    if pq.ParquetFile(temp).metadata.num_rows!=len(origins)*len(HORIZONS)*2:
        raise ValueError("Incomplete output cardinality")
    os.replace(temp,path)
    receipt=dict(rows=len(origins)*len(HORIZONS)*2,origins=len(origins),dates=len(tasks),
        code_sha256=sha(Path(__file__)),origins_sha256=sha(origins_file),output_sha256=sha(path),
        catalog_sha256=sha(ROOT/"training_catalog.json"),horizon_minutes=list(HORIZONS),
        latency_ns=LATENCY_NS,roundtrip_additional_commission=0,max_signal_to_fill_ns=NS,
        support="Native final BBO per availability timestamp. All bundled rows valid, positive size and one epoch. Gaps >15s break. 17:00 America/New_York excluded.",
        basis="Uninterrupted original leg from paid parent exit. Fresh leg pays executable entry and liquidation sides.",
        timeout="Pre-scheduled relative to original paid exit. First native quote at or after due, within 1s. Earlier trigger commands use 100ms transmission.",
        clean="Before timer, touch +kR before -1R. Adverse wins ties. Determined barriers survive later censoring.",
        excursion="Nonnegative best cash, worst loss and maximum peak-to-later-mark drawdown; include spread and realized last quote. Missing full terminal implies null excursion.",
        per_date=receipts)
    (root/"replay.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    return receipt


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=OUT)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    output=build(args.root,args.workers)
    print(f"Saved {output['rows']} rows from {output['dates']} dates")
