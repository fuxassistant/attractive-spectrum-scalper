"""Live flat decisions and independent native trade alternatives for long rotation games."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile

from numba import njit
import numpy as np
import pandas as pd

from experiments.amplitude_oracle_v1 import episodes, kernel
from experiments.amplitude_oracle_v1.run import sha256
from .quote_null_data import projected_day, quote_ticks, seeded, write_json

HERE = Path(__file__).resolve().parent
NS = kernel.NS
CFG = json.loads((HERE/"rotation_protocol.json").read_text())


def schedule(date, cfg=CFG):
    origin = episodes._minute(cfg["grid_start"])
    close = episodes._minute(cfg["session_deadline"])
    pairs = [(d,b) for d in cfg["game_minutes"] for b in cfg["fill_budgets"]]
    rows = []
    while True:
        group = len(rows)//len(pairs)
        for index in seeded("rotation-schedule",date,group).permutation(len(pairs)):
            minutes,budget = pairs[index]
            deadline = origin + minutes*60
            if deadline > close:
                return rows
            rows.append((origin,deadline,budget))
            origin = deadline + cfg["slot_cooldown_s"]


@njit(cache=True)
def contacts(t,bid,ask,origin,end,low,width,touch,confirm,rearm,invalid,ttl_ns):
    """Freshly armed, two-sided contact/reclaim signals, in native publication order."""
    armed = np.zeros(2, np.bool_)
    touched = np.full(2, -1, np.int64)
    anchor = np.searchsorted(t,origin,"right")-1
    low2=int(np.rint(low*20))
    width2=int(np.rint(width*20))
    t100=int(np.rint(touch*100)); c100=int(np.rint((touch+confirm)*100))
    r100=int(np.rint(rearm*100)); i100=int(np.rint(invalid*100))
    z2=int(np.rint(bid[anchor]*10))+int(np.rint(ask[anchor]*10))-low2
    armed[0],armed[1] = z2*100 >= r100*width2, (width2-z2)*100 >= r100*width2
    rows = [(np.int64(-1),np.int64(-1),np.int64(-1),np.int64(-1))]
    i = anchor
    while i+1 < t.size and t[i+1] < end:
        i = kernel._next_group(t,i)
        z2=int(np.rint(bid[i]*10))+int(np.rint(ask[i]*10))-low2
        for k in range(2):
            d100 = 100*(z2 if k == 0 else width2-z2)
            if touched[k] >= 0:
                if t[i]-touched[k] > ttl_ns or d100 < -i100*width2:
                    touched[k] = -1
                    armed[k] = False
                elif d100 >= c100*width2:
                    rows.append((t[i],touched[k],1 if k == 0 else -1,i))
                    touched[k] = -1
                    armed[k] = False
            elif armed[k] and d100 <= t100*width2:
                armed[k] = False
                if d100 >= -i100*width2:
                    touched[k] = t[i]
            if d100 >= r100*width2:
                armed[k] = True
    return rows[1:]


def _even_round(numerator,denominator):
    """Round exact rational ticks to nearest tick, choose even tick at exact half."""
    quotient,remainder=divmod(numerator,denominator)
    return quotient+int(2*remainder>denominator or (2*remainder==denominator and quotient%2))


def bracket(side,low,width,fraction,stop_fraction):
    low2=int(np.rint(low*20))
    width2=int(np.rint(width*20))
    edge2=low2 if side==1 else low2+width2
    ratio=int(round(fraction*100)); guard_ratio=int(round(stop_fraction*100))
    target=_even_round(edge2*100+side*width2*ratio,200)
    stop=_even_round(edge2*100-side*width2*guard_ratio,200)
    guard=_even_round(edge2,2)-side
    stop=min(guard,stop) if side==1 else max(guard,stop)
    return edge2/20,target/10,stop/10


def native_trade(tape,signal,quote_i,side,low,width,target_frac,end,latency_ms,fee,cfg):
    t,bid,ask=tape
    lag=round(latency_ms*1e6)
    arrival=signal+lag
    edge,target,stop=bracket(side,low,width,target_frac,cfg["stop_fraction"])
    r=dict(status=2,reason=9,entry_ns=-1,exit_ns=-1,entry_px=np.nan,exit_px=np.nan,
           net=np.nan,mae=np.nan,mfe=np.nan,giveback=np.nan,target=target,stop=stop)
    if arrival>=end:
        r.update(status=3,reason=2,net=0.)
        return r
    i,err=kernel._advance(t,bid,ask,quote_i,arrival,int(cfg["max_gap_s"]*NS))
    if err>=0:
        r["reason"]=err
        return r
    hold=min(cfg["hold_s"],(end-arrival)/NS)
    plan=np.array([side,edge,0.,target,stop,hold,0.,0.])
    result=np.full(12,np.nan)
    kernel._position(t,bid,ask,i,arrival,signal,plan,lag,fee,int(cfg["max_gap_s"]*NS),result)
    r.update(status=int(result[0]),reason=int(result[11]),entry_ns=arrival,entry_px=result[7],
             exit_ns=signal+int(result[10]) if np.isfinite(result[10]) else -1,
             exit_px=result[8],net=result[3],mae=result[4],mfe=result[5],giveback=result[6])
    return r


def grid_and_geometry(day,sched,cfg):
    t0=pd.Timestamp(day.date,tz="UTC").value
    seconds=episodes._minute(cfg["session_deadline"])+1
    grid=t0+np.arange(seconds,dtype=np.int64)*NS
    ix=day.t_ns.searchsorted(grid,"right")-1
    ic=np.maximum(ix,0)
    seg=np.where((ix>=0)&(grid-day.t_ns[ic]<=cfg["max_gap_s"]*NS),day.segment[ic],-1)
    mids=(np.rint(day.bid[ic]*10)+np.rint(day.ask[ic]*10))/20.
    adm=day.admission_ns.searchsorted(grid,"right")-1
    ac=np.maximum(adm,0)
    ok=(adm>=0)&(grid-day.admission_ns[ac]<=2*NS)&day.admission_ok[ac]&(day.admission_epoch[ac]==day.epoch[ic])
    g=[]
    for s,e,budget in sched:
        row=dict(origin_ns=int(grid[s]),end_ns=int(grid[e]),minutes=(e-s)//60,budget=budget,
                 lower=np.nan,upper=np.nan,width=np.nan,risk=np.nan,initial_cycles=0,
                 initial_crosses=0,quote_i=int(ic[s]),segment=int(seg[s]),support_end_ns=-1)
        reason="OK"
        if grid[s]<day.selection_ns:
            reason="CONTRACT_NOT_SELECTED"
        elif seg[s]<0 or not ok[s]:
            reason="NOT_ADMITTED"
        elif s<cfg["lookback_s"] or seg[s-cfg["lookback_s"]]!=seg[s] or np.any(seg[s-cfg["lookback_s"]:s+1]!=seg[s]):
            reason="UNSUPPORTED_PAST"
        else:
            past=mids[s-720:s-360]
            low,high=float(past.min()),float(past.max())
            w=round((high-low)*20)/20.
            row.update(lower=low,upper=high,width=w,risk=max(cfg["risk_floor"],cfg["risk_fraction"]*w))
            if w+1e-9<cfg["minimum_width"]:
                reason="NARROW"
            else:
                visits=episodes._visits(np.round((mids[s-360:s+1]-low)/w,12))
                row.update(initial_cycles=visits["iterations"],initial_crosses=visits["center_crossings"])
        row["reason"]=reason
        g.append(row)
    return g,t0,mids


def live_facts(day,mids,t0,clocks,game,contacts_so_far):
    """At each clock, join native quote and preceding 120 completed 1-second observations."""
    clocks=np.asarray(clocks,dtype=np.int64)
    ix=day.t_ns.searchsorted(clocks,"right")-1
    aid=day.admission_ns.searchsorted(clocks,"right")-1
    ac=np.maximum(aid,0)
    admissible=(aid>=0)&(clocks-day.admission_ns[ac]<=2*NS)&(day.admission_epoch[ac]==day.epoch[ix])&day.admission_ok[ac]
    secs=(clocks-t0)//NS
    low=game["lower"]; w=game["width"]
    mid=np.round(((np.rint(day.bid[ix]*10)+np.rint(day.ask[ix]*10))/20.-low)/w,12)
    # Sample whole seconds strictly preceding each fractional or exact decision;
    # include the current executable mid separately to handle the final partial second.
    idx=secs[:,None]-np.arange(120,0,-1)[None,:]
    z=np.round((mids[idx]-low)/w,12)
    lows=z.min(axis=1); highs=z.max(axis=1)
    s=np.maximum(0,contacts_so_far)
    return dict(pos=mid,spread=(day.ask[ix]-day.bid[ix])/w,lower_shift=lows,upper_shift=highs-1,
                width_ratio=highs-lows,lower_out=(z<-.10).mean(axis=1),upper_out=(z>1.10).mean(axis=1),
                drift=(mid-z[:,0]),efficiency=np.abs(mid-z[:,0])/np.maximum(1e-8,np.abs(np.diff(z,axis=1)).sum(axis=1)+np.abs(mid-z[:,-1])),
                recent_travel=np.abs(np.diff(z,axis=1)).sum(axis=1),
                seen_contacts=s,admitted=admissible)


def one_world(day,world,cfg):
    sched=schedule(day.date,cfg)
    games,t0,mids=grid_and_geometry(day,sched,cfg)
    bounds=np.r_[np.flatnonzero(np.diff(day.segment))+1,len(day.t_ns)]
    state_parts=[]; fills=[]
    for j,g in enumerate(games):
        tag=dict(date=day.date,world=world,gid=j)
        g.update(tag)
        if g["reason"]!="OK":
            continue
        origin,end,w,low=g["origin_ns"],g["end_ns"],g["width"],g["lower"]
        i=g["quote_i"]
        hi=bounds[np.searchsorted(bounds,i,"right")]
        hi=min(hi,day.t_ns.searchsorted(end+6*NS,"right"))
        tape=(day.t_ns[i:hi],day.bid[i:hi],day.ask[i:hi])
        support=int(min(end,tape[0][-1]))
        g["support_end_ns"]=support
        if support<origin:
            continue
        sig=contacts(*tape,origin,end,low,w,cfg["touch_fraction"],cfg["confirm_fraction"],
                     cfg["rearm_fraction"],cfg["failed_visit_fraction"],int(cfg["visit_ttl_s"]*NS))
        sigs=np.array([v[0] for v in sig],dtype=np.int64)
        if len(np.unique(sigs))!=len(sigs):
            raise ValueError("Ambiguous simultaneous confirmations")
        clocks=np.arange(origin,min(support+1,end),cfg["heartbeat_s"]*NS,dtype=np.int64)
        public=set(map(int,clocks))|set(map(int,sigs))
        state_clocks=set(public)
        info={}
        for number,(signal,touch,side,k) in enumerate(sig):
            info[signal]=(number,touch,side)
            for template,target_frac in cfg["templates"]:
                for cond,lag,fee in (("base",cfg["latency_ms"],cfg["fee"]),("stress",cfg["stress_latency_ms"],cfg["stress_fee"])):
                    f=native_trade(tape,int(signal),int(k),int(side),low,w,target_frac,end,lag,fee,cfg)
                    fills.append(dict(**tag,cid=number,signal_ns=signal,visit_ns=touch,side=side,template=template,cost=cond,**f))
                    release=f["exit_ns"]+int(cfg["post_exit_cooldown_s"]*NS)
                    if f["status"]==1 and release<end and release<=support:
                        state_clocks.add(release)
        clocks=np.array(sorted(state_clocks),dtype=np.int64)
        if not len(clocks):
            continue
        visible=sigs.searchsorted(clocks,"right")
        ci,touch,side=zip(*(info.get(int(c),(-1,-1,0)) for c in clocks))
        facts=live_facts(day,mids,t0,clocks,g,visible)
        directions=np.array([v[2] for v in sig],dtype=np.int64)
        reversals=np.r_[0,np.cumsum(np.r_[0,np.diff(directions)!=0])] if len(sig) else np.array([0])
        facts["seen_alternations"]=reversals[visible]
        state_parts.append(pd.DataFrame(dict(**tag,clock_ns=clocks,public=np.isin(clocks,list(public)),
                                             cid=ci,visit_ns=touch,side=side,**facts)))
    return pd.DataFrame(games),pd.concat(state_parts,ignore_index=True) if state_parts else pd.DataFrame(),pd.DataFrame(fills)


def day_job(args):
    date,out,cfg=args
    dest=out/date
    if (dest/"receipt.json").is_file():
        rec=json.loads((dest/"receipt.json").read_text())
        if all(sha256(dest/k)==h for k,h in rec["files"].items()):
            return rec
        raise ValueError("Damaged day "+date)
    day=episodes.load_native(date,cfg["max_gap_s"])
    bt,at=quote_ticks(day)
    worlds=[("real",0,0)]+[(f"b{b:03d}_s{s:03d}",b,s) for b in cfg["null_blocks"] for s in cfg["seeds"]]
    data=[[],[],[]]; hashes={}
    for world,b,s in worlds:
        tape=day
        if b:
            tape,hashes[world]=projected_day(day,bt,at,b,s)
        for tables,df in zip(data,one_world(tape,world,cfg)):
            if not df.empty:
                tables.append(df)
    temp=Path(tempfile.mkdtemp(prefix=f".{date}-",dir=out))
    rec=dict(date=date,quotes_hash=day.source_sha256,admission_hash=episodes._development_catalog()[date]["feature_sha256"],
             path_hash=hashes,files={},rows={})
    for name,frames in zip(["games","states","fills"],data):
        if frames:
            df=pd.concat(frames,ignore_index=True)
            path=temp/(name+".parquet")
            df.to_parquet(path,index=False,compression="zstd")
            rec["files"][path.name]=sha256(path)
            rec["rows"][name]=len(df)
    write_json(temp/"receipt.json",rec)
    temp.rename(dest)
    return rec


def build(out,workers,dates):
    dates=dates or [d for d in episodes.development_days() if "2025-10-01"<=d<"2026-05-01"]
    if not 1<=workers<=2 or any(d not in episodes.development_days() for d in dates):
        raise ValueError("Invalid worker count or unsupported date")
    out.mkdir(exist_ok=True,parents=True)
    sources=["rotation_data.py","rotation_protocol.json","quote_null_data.py","../amplitude_oracle_v1/kernel.py","../amplitude_oracle_v1/episodes.py"]
    identity=dict(config=CFG,dates=dates,code={f:sha256(HERE/f) for f in sources})
    protocol=out/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())!=identity:
        raise ValueError("Different dataset identity")
    write_json(protocol,identity)
    days=out/"days"
    days.mkdir(exist_ok=True)
    receipts=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rec in pool.map(day_job,[(d,days,CFG) for d in dates],chunksize=1):
            receipts.append(rec)
            if len(receipts)%5==0 or len(receipts)==len(dates):
                print(len(receipts),len(dates),rec["date"],rec["rows"],flush=True)
    write_json(out/"receipt.json",dict(status="COMPLETE",days=receipts,identity=sha256(protocol)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--dates",nargs="+")
    args=p.parse_args()
    build(args.out,args.workers,args.dates)
