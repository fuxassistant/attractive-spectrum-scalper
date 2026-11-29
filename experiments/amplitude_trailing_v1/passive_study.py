"""One-lot passive order selection conditional on a common, already observed amplitude signal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256
from spectrum.market import queue
from . import dynamic_engine as dyn
from .build import write_json

NS=10**9
LAT=100_000_000
TICK=100_000_000
RULES=np.array([[0,0,0,5,10,-1],[1,.50,.35,2,10,-1]])
MODES=["market"]+[f"rest_{depth}_{ttl}_{fb}" for depth in [0,1] for ttl in [3,15,45] for fb in ["expire","cross"]]


def path_exit(day,ends,start,paid,row):
    i=np.searchsorted(day.t_ns,start,side="right")-1
    if i<0 or day.segment[i]!=row.segment:raise ValueError("Unsupported fill")
    last=ends[np.searchsorted(ends,i,side="right")]
    support=min(start+540*NS,day.t_ns[last-1])
    right=np.searchsorted(day.t_ns,support,side="right")
    ts=day.t_ns[i:right]
    q=(day.bid[i:right] if row.side==1 else day.ask[i:right])
    final=np.r_[np.flatnonzero(ts[1:]!=ts[:-1]),len(ts)-1]
    q=q[final];take=np.r_[True,q[1:]!=q[:-1]]
    times=ts[final[take]].copy()-start;times[0]=0
    mark=np.rint((q[take]-paid)*row.side*10).astype(np.int32)
    return dyn.run_rules(times,mark,support-start,row.risk_unit*10,
        round((row.stop_level-paid)*row.side*10),round((row.target_level-paid)*row.side*10),RULES)


def outcome(day,ends,row,status,when,px,method):
    out=dict(method=method,status=status,fill_ns=when,fill_px=px)
    for k in ["hard","trail"]:
        for m in ["net","mae","giveback","hold","amend","post10","halfspread"]:
            out[k+"_"+m]=0. if status==0 and m=="net" else np.nan
    if status!=1:return out
    i=np.searchsorted(day.t_ns,when,side="right")-1
    z=path_exit(day,ends,when,px,row)
    j=np.searchsorted(day.t_ns,when+10*NS,side="right")-1
    mid=(day.bid[i]+day.ask[i])*.5
    m10=(day.bid[j]+day.ask[j])*.5
    for k,v in zip(["hard","trail"],z):
        if v[0]==1:
            for m,n in [("net",1),("mae",2),("giveback",3),("hold",4),("amend",5)]:out[k+"_"+m]=v[n]
        out[k+"_halfspread"]=row.side*(px-mid)   # may be negative on passive entries
        if when+10*NS<=day.t_ns[-1] and day.segment[j]==day.segment[i] and when+10*NS-day.t_ns[j]<=5*NS:
            out[k+"_post10"]=row.side*(m10-mid)
    return out


def collect(study,out,record,tape):
    date=record["entry"]["selection"]["date"]
    day=episodes.load_native(date)
    ends=np.r_[np.flatnonzero(day.segment[1:]!=day.segment[:-1])+1,len(day.t_ns)]
    last=np.flatnonzero((tape["flags"]&128)!=0)
    if not len(last) or last[-1]!=len(tape["ts"])-1 or not np.array_equal(tape["ts"][last],day.t_ns):
        raise ValueError("Native publication mismatch")
    # Group clock is observable. Raw order mutations inside a group retain their reported order.
    grouped=tape.copy();grouped["ts"]=np.repeat(day.t_ns,np.diff(np.r_[-1,last])).astype(np.int64)
    src=study/"days"/date
    orig=pd.read_parquet(src/"origins.parquet")
    keys=["origin_id","decision_ns","segment","position_frac","width","spread","iterations","center_shift_frac","width_change_frac","path_efficiency"]
    f=pd.read_parquet(src/"entries.parquet").merge(orig[keys],on="origin_id",validate="many_to_one")
    f=f[f.side.eq(np.where(f.position_frac<=.5,1,-1))].reset_index(drop=True)
    probes=[];metadata={};result=[]
    def attach(row,o,kind="",ahead=np.nan,proof=np.nan):
        result.append(dict(date=date,origin_id=row.origin_id,entry_id=row.entry_id,entry_mode=row.entry_mode,
            risk=row.risk_unit,side=row.side,spread=row.spread,width=row.width,position=row.position_frac,
            iterations=row.iterations,center_shift=row.center_shift_frac,width_change=row.width_change_frac,
            efficiency=row.path_efficiency,fill_proof=kind,ahead=ahead,queue_status=proof,**o))
    for row in f.itertuples():
        if row.entry_status!=1:
            for method in MODES:attach(row,outcome(day,ends,row,2 if row.entry_status==2 else 0,-1,np.nan,method),"no_signal_or_unresolved")
            continue
        arrival=row.decision_ns+row.entry_offset_ns
        signal=arrival-LAT
        i=np.searchsorted(day.t_ns,signal,side="right")-1
        j=np.searchsorted(day.t_ns,arrival,side="right")-1
        if day.segment[i]!=row.segment or day.segment[j]!=row.segment:
            raise ValueError("Anchoring outside segment")
        attach(row,outcome(day,ends,row,1,arrival,row.entry_price,"market"),"aggressive")
        for depth in [0,1]:
            px=round((day.bid[i] if row.side==1 else day.ask[i])-row.side*.10*depth,8)
            reject=px>=day.ask[j]-1e-8 if row.side==1 else px<=day.bid[j]+1e-8
            for ttl in [3,15,45]:
                expiry=min(arrival+ttl*NS,row.decision_ns+120*NS)
                # Placement is strictly after any market group at the exact same clock.
                start=arrival+1
                key=len(metadata);metadata[key]=(row,depth,ttl,arrival,expiry,px,reject)
                if not reject and start<=expiry:probes.append((key,start,row.side,round(px*1e9),expiry))
    ids={}
    if probes:
        p=np.array(probes,np.int64)
        status,fill,kind,ahead=queue.probe(grouped,p[:,1],p[:,2],p[:,3],p[:,4])
        queue.check_fill_proofs(grouped,p[:,1],p[:,2],p[:,3],status,fill)
        ids={int(k):(int(s),int(t),int(fk),int(a)) for k,s,t,fk,a in zip(p[:,0],status,fill,kind,ahead)}
    for key,(row,depth,ttl,arr,expiry,px,reject) in metadata.items():
        qstat,t,kind,ahead=ids.get(key,(queue.EXPIRED,0,0,0))
        ai=np.searchsorted(day.t_ns,arr,side="right")-1
        support=day.t_ns[ends[np.searchsorted(ends,ai,side="right")]-1]
        cert=qstat==queue.FILLED and t<=support
        lost=(not cert and not reject and (support<expiry or qstat in [queue.CENSORED,queue.UNPLACED]))
        for fallback in ["expire","cross"]:
            name=f"rest_{depth}_{ttl}_{fallback}"
            if cert:stat,when,paid,reason=1,t,px,queue.KIND[kind]
            elif lost:stat,when,paid,reason=2,-1,np.nan,"unknown"
            else:
                stat,when,paid,reason=0,-1,np.nan,"post_reject" if reject else "expired"
                if fallback=="cross":
                    send=(arr if reject else expiry)+LAT
                    if send<=row.decision_ns+120*NS:
                        if send>support:
                            stat,reason=2,"fallback_unknown"
                        else:
                            ix=np.searchsorted(day.t_ns,send,side="right")-1
                            paid=(day.ask[ix] if row.side==1 else day.bid[ix])
                            stat,when,reason=1,send,"fallback_cross"
            attach(row,outcome(day,ends,row,stat,when,paid,name),reason,ahead if key in ids else np.nan,qstat)
    frame=pd.DataFrame(result)
    if len(frame)!=len(f)*len(MODES) or frame.duplicated(["entry_id","method"]).any():
        raise ValueError("Incomplete matched action table")
    dest=out/(date+".parquet");tmp=dest.with_suffix(".partial")
    frame.to_parquet(tmp,index=False,compression="zstd");tmp.replace(dest)
    return len(probes)


def member_job(args):
    member,rows,study,out=args; bykey={r["key"]:r for r in rows}
    req=[dict(key=r["key"],**{k:r["entry"][k] for k in ["first_ordinal","last_ordinal","route","records"]})
         for r in rows if not (out/(r["entry"]["selection"]["date"]+".parquet")).exists()]
    if req:
        for key,tape in queue.capture_tapes(member["archive"],member["member"],req,block_records=262144):
            collect(study,out,bykey[key],tape)
    print("completed member",member["key"],flush=True)


def build(study,out,jobs,period):
    cat=episodes._development_catalog()
    dates=[d for d in sorted(cat) if (d<"2026-03-01")== (period=="train")]
    members={m["key"]:m for m in json.loads((episodes.CATALOG/"run_config.json").read_text())["members"]}
    groups={}
    for date in dates:
        r=cat[date];groups.setdefault(r["entry"]["member_key"],[]).append(r)
    ds=out/"days";ds.mkdir(parents=True,exist_ok=True)
    cfg=dict(dates=dates,code=sha256(Path(__file__)),parent=sha256(study/"receipt.json"),queue_source=sha256(Path(queue.__file__)),
             kernel=sha256(Path(dyn.__file__)),protocol=sha256(Path(__file__).with_name("passive_protocol.json")),
             members={k:members[k]["sha256"] for k in groups},methods=MODES)
    pp=out/"protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=cfg:raise ValueError("Changed passive corpus contract")
    write_json(pp,cfg)
    with ProcessPoolExecutor(max_workers=jobs) as pool:list(pool.map(member_job,[(members[k],v,study,ds) for k,v in groups.items()]))
    write_json(out/"complete.json",{d:sha256(ds/(d+".parquet")) for d in dates})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--period",choices=["train","test"],default="train");p.add_argument("--jobs",type=int,default=1)
    a=p.parse_args();build(a.study,a.out,a.jobs,a.period)
