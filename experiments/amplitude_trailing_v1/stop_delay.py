"""Post-breach observation clocks while the incumbent protective order is still live."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

from experiments.amplitude_oracle_v1 import episodes
from .build import HERE,sha256,write_json
from .stop_state import NS,second_book,flow_features


@njit(cache=True)
def active_at(ts,bid,ask,start,end,at,side,stop,target):
    """Replay past observations, target and resettable timer to the instant of choice."""
    i=np.searchsorted(ts,start,side="right")-1
    if i<0 or ts[-1]<start:return -1,0,0,0,0,0
    now=start
    breach=-1;duration=0.;reclaims=0;worst=0.;best=-np.inf
    while True:
        p=(bid[i] if side==1 else ask[i])
        away=(p-stop)*side
        worst=min(worst,away);best=max(best,away)
        if now>=end:return 0,7,duration,reclaims,worst,best
        if side*(p-target)>=0:return 0,3,duration,reclaims,worst,best
        if away>0:
            if breach>=0:reclaims+=1
            breach=-1
        else:
            if breach<0:breach=now
            if -away+1e-10>=.5:return 0,6,duration,reclaims,worst,best
            if now>=breach+8*NS:return 0,5,duration,reclaims,worst,best
        if now==at:return 1,-1,duration,reclaims,worst,best
        step=min(end,at)
        if breach>=0:step=min(step,breach+8*NS)
        if i+1<len(ts):step=min(step,ts[i+1])
        if step>ts[-1]:return -1,9,duration,reclaims,worst,best
        if breach>=0:duration+=(step-now)/NS
        now=step;i=np.searchsorted(ts,now,side="right")-1


def extract_day(args):
    date,study,run,out,cfg,first=args
    source=run/"days"/date
    dst=out/"days"/date;dst.mkdir(exist_ok=False)
    if not (source/"states.parquet").exists():return dict(date=date,states=0)
    states=pd.read_parquet(source/"states.parquet")
    target=pd.read_parquet(source/"payoffs.parquet",filters=[
        ("target_fraction","=",.5),("latency_ms","=",100),("guard","in",["hard","primary"])])
    outcomes=target.pivot(index="entry_id",columns="guard",values="net")
    entries=pd.read_parquet(study/"days"/date/"entries.parquet").set_index("entry_id")
    d=episodes.load_native(date)
    bs=pq.read_table(d.source,columns=["bid_size","ask_size"])
    bsz,asz=bs["bid_size"].to_numpy(),bs["ask_size"].to_numpy()
    book,pub,segments=second_book(Path(d.source).with_name("seconds.parquet"),2)
    bounds=np.r_[0,np.flatnonzero(d.segment[1:]!=d.segment[:-1])+1,len(d.t_ns)]
    xs,ys=[],[]
    for s in states.itertuples(index=False):
        e=entries.loc[s.entry_id]
        oi=np.searchsorted(d.t_ns,s.decision_ns,"right")-1
        seg=np.searchsorted(bounds,oi,"right")-1
        lo,hi=bounds[seg:seg+2]
        ts,bid,ask=d.t_ns[lo:hi],d.bid[lo:hi],d.ask[lo:hi]
        bi=lo+np.searchsorted(ts,s.breach_ns,"right")-1
        ep=d.epoch[bi]
        mark=bid if e.side==1 else ask
        end=s.entry_ns+540*NS
        for delay in cfg["delays_s"]:
            at=s.breach_ns+delay*NS
            active,reason,under,nreclaim,worst,best=active_at(ts,bid,ask,s.breach_ns,end,at,
                                                            e.side,e.stop_level,e.target_level)
            xi=dict(entry_id=s.entry_id,origin_id=s.origin_id,date=date,split=s.split,delay_s=delay,
                    active=active,reason=reason,canonical=s.canonical,side=e.side,
                    observation_ns=-1,breach_ns=s.breach_ns,entry_ns=s.entry_ns,flow_available_ns=-1)
            yi=dict(entry_id=s.entry_id,date=date,delay_s=delay,hard=outcomes.hard.at[s.entry_id],
                    grace=outcomes.primary.at[s.entry_id],close_100=np.nan,close_250=np.nan)
            if active==1:
                i=np.searchsorted(ts,at,"right")-1
                xi.update(observation_ns=at,breach_ns=s.breach_ns,entry_ns=s.entry_ns,risk_unit=s.risk_unit,
                          age_at_breach=s.elapsed_s,init_penetration_R=s.penetration_R,init_peak_R=s.peak_R,
                          init_drift5_R=s.drift_5s,init_book_pressure4=s.book_pressure4,
                          init_flow5=s.flow_imbalance_5s,full_width=s.width,is_return=s.is_return,
                          ny_local_second=s.ny_local_second,half_crossings=s.half_crossings,
                          path_efficiency=s.path_efficiency,under_fraction=under/delay,
                          reclaim_count=nreclaim,worst_inside_R=worst/s.risk_unit,best_inside_R=best/s.risk_unit,
                          current_inside_R=e.side*(mark[i]-e.stop_level)/s.risk_unit,
                          current_delta_R=e.side*(mark[i]-s.breach_px)/s.risk_unit,
                          current_giveback_R=(best-e.side*(mark[i]-e.stop_level))/s.risk_unit,
                          spread_change=ask[i]-bid[i]-s.breach_spread,amend_activity=np.log1p(lo+i-bi),
                          depth_top=e.side*(bsz[lo+i]-asz[lo+i])/(bsz[lo+i]+asz[lo+i])
                              if bsz[lo+i]+asz[lo+i] else np.nan)
                xi.update(flow_features(book,pub,segments,at,ep,e.side,first))
                xi["change_pressure4"]=xi["book_pressure4"]-s.book_pressure4
                xi["change_flow5"]=xi["flow_imbalance_5s"]-s.flow_imbalance_5s
                if xi["flow_available_ns"]>at:raise ValueError("Flow not yet known")
                for latency in (100,250):
                    clock=min(at+latency*1_000_000,end)
                    if clock<=ts[-1]:
                        j=np.searchsorted(ts,clock,"right")-1
                        yi[f"close_{latency}"]=float(e.side*(mark[j]-e.entry_price)-.3)
            xs.append(xi);ys.append(yi)
    pd.DataFrame(xs).to_parquet(dst/"states.parquet",index=False)
    pd.DataFrame(ys).to_parquet(dst/"payoffs.parquet",index=False)
    return dict(date=date,states=len(xs),active=sum(r["active"]==1 for r in xs))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stop",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--finish-existing",action="store_true",help="Validate/reassemble existing full daily checkpoints.")
    args=parser.parse_args()
    run,out=args.stop,args.out;study=run.parent
    dates=json.loads((run/"receipt.json").read_text())["dates"]
    if any(d>=episodes.DEVELOPMENT_END for d in dates):raise ValueError("Development only")
    cfg=json.loads((HERE/"stop_delay_protocol.json").read_text());first=json.loads((run/"protocol.json").read_text())
    if not args.finish_existing:
        (out/"days").mkdir(parents=True,exist_ok=False);write_json(out/"protocol.json",cfg)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(extract_day,[(d,study,run,out,cfg,first) for d in dates]))
    elif json.loads((out/"protocol.json").read_text())!=cfg:
        raise ValueError("Protocol changed")
    records=[]
    tables={"states":[],"payoffs":[]}
    for d in dates:
        src=run/"days"/d/"states.parquet"
        expected=set(pd.read_parquet(src,columns=["entry_id"]).entry_id) if src.exists() else set()
        if not expected:
            records.append(dict(date=d,states=0,active=0))
            continue
        keys={(eid,w) for eid in expected for w in cfg["delays_s"]}
        for name,lst in tables.items():
            chunk=pd.read_parquet(out/"days"/d/(name+".parquet"))
            if len(chunk)!=len(keys) or set(zip(chunk.entry_id,chunk.delay_s))!=keys:
                raise ValueError(f"Incomplete {name} for {d}")
            lst.append(chunk)
        s=tables["states"][-1]
        records.append(dict(date=d,states=len(s),active=int((s.active==1).sum())))
    for name,lst in tables.items():
        joined=pd.concat(lst,ignore_index=True)
        if name=="states" and any(joined[col].dtype!=np.int64 for col in
                                    ("observation_ns","flow_available_ns","breach_ns","entry_ns")):
            raise ValueError("Integer decision clocks required")
        joined.to_parquet(out/(name+".parquet"),index=False,compression="zstd")
    write_json(out/"receipt.json",dict(status="DELAY_STATES_BUILT",dates=dates,days=records,
        first_stop_receipt_sha256=sha256(run/"receipt.json"),code_sha256=sha256(Path(__file__)),
        sha256={n:sha256(out/(n+".parquet")) for n in ("states","payoffs")}))


if __name__=="__main__":
    main()
