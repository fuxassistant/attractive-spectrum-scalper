"""Validate the two resting legs with simultaneous native V5 FIFO probes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
from spectrum.market import queue
from experiments.sixhour_exit.passive import through_expiry
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from .dataset import OUT,RES


def day_replay(day,g,source):
    raw,t,b,a,seg=tape(day)
    last=np.flatnonzero((source["flags"]&128)!=0)
    assert len(last) and last[-1]==len(source["ts"])-1
    ends=source["ts"][last]
    np.testing.assert_array_equal(ends[np.r_[True,ends[1:]!=ends[:-1]]],raw)
    grouped=dict(source)
    grouped["ts"]=np.repeat(ends,np.diff(np.r_[-1,last]))
    legs=[];requests=[]
    for r in g.itertuples():
        arrival=r.signal+LAT;ack=r.expiry+LAT
        i=index_at(raw,t,seg,r.signal);j=index_at(raw,t,seg,arrival)
        for direction,limit in [(1,r.lower),(-1,r.upper)]:
            ix=len(legs)
            record=dict(id=r.id,stage=r.stage,horizon=r.horizon,day=day,side=direction,limit=limit,
                        arrival=arrival,ack=ack,status=-1,fill=-1,price=np.nan,proof="",ahead=-1,viol=0)
            if i>=0 and j>=i and seg[j]==seg[i]:
                if arrival>=ack:record.update(status=0,proof="cancel_before_placement")
                elif direction==1 and a[j]/10.<=limit+1.e-8:
                    record.update(status=1,fill=arrival,price=a[j]/10.,proof="marketable_ask")
                elif direction==-1 and b[j]/10.>=limit-1.e-8:
                    record.update(status=1,fill=arrival,price=b[j]/10.,proof="marketable_bid")
                else:
                    requests.append((ix,arrival+1,direction,int(round(limit*10))*LAT,ack-1))
            legs.append(record)
    if requests:
        args=np.asarray(requests,dtype=np.int64)
        feed=through_expiry(grouped,int(args[:,4].max()))
        status,when,kind,ahead=queue.probe(feed,*[args[:,j] for j in range(1,5)])
        violations=queue.probe.violations.copy()
        queue.check_fill_proofs(feed,args[:,1],args[:,2],args[:,3],status,when)
        for ix,st,stamp,proof,volume,bad in zip(args[:,0],status,when,kind,ahead,violations):
            r=legs[int(ix)]
            j=index_at(raw,t,seg,r["arrival"])
            proof_at=int(stamp) if st==queue.FILLED else int(r["ack"])
            k=index_at(raw,t,seg,proof_at)
            r["ahead"]=int(volume);r["viol"]=int(bad)
            if k<j or seg[k]!=seg[j] or bad>0:continue
            if st==queue.FILLED:
                r.update(status=1,fill=int(stamp),proof=queue.KIND[int(proof)],price=r["limit"])
            elif st==queue.EXPIRED:r.update(status=0,proof="expired")
    by={(r["id"],r["stage"],r["horizon"],r["side"]):r for r in legs}
    changes=[]
    for r in g.itertuples():
        key=(r.id,r.stage,r.horizon)
        buy=by[(*key,1)];sell=by[(*key,-1)]
        result=dict(id=r.id,stage=r.stage,horizon=r.horizon,day=day,split=r.split,signal=r.signal,
            score=r.score,gate=r.gate,expiry=r.expiry,method="fifo",status=-1,entry=-1,exit=-1,endX=-1,
            side=0,opening=np.nan,closing=np.nan,pnlX=np.nan)
        fills=[x for x in [buy,sell] if x["status"]==1]
        if min(buy["status"],sell["status"])<0:
            changes.append(result);continue
        if len(fills)==2:
            first,second=sorted(fills,key=lambda v:v["fill"])
            result.update(status=2,entry=first["fill"],exit=second["fill"],endX=second["fill"],
                          side=(first["side"] if first["fill"]!=second["fill"] else 0),
                          opening=first["price"],closing=second["price"],pnlX=sell["price"]-buy["price"])
        elif len(fills)==1:
            leg=fills[0];done=leg["ack"]+LAT
            i=index_at(raw,t,seg,leg["fill"]);j=index_at(raw,t,seg,done)
            if i>=0 and j>=i and seg[j]==seg[i]:
                px=b[j]/10. if leg["side"]==1 else a[j]/10.
                result.update(status=1,entry=leg["fill"],exit=done,endX=done,side=leg["side"],
                              opening=leg["price"],closing=px,pnlX=leg["side"]*(px-leg["price"]))
        else:result.update(status=0,endX=buy["ack"],pnlX=0.)
        changes.append(result)
    return pd.DataFrame(legs),pd.DataFrame(changes)


def run(choice):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    receipt=json.loads((RES/"sixhour_exit/passive/protocol.json").read_text(encoding="utf8"))
    assert receipt["queue_version"]==queue.VERSION and receipt["queue_sha"]==hashlib.sha256(Path(queue.__file__).read_bytes()).hexdigest()
    sources={x["day"]:x for x in receipt["sources"]}
    base=pd.read_parquet(OUT/"poi_range_pairs.parquet").query("method=='trade_through'")
    dates=sorted(base.day.unique())
    if choice=="september":dates=[d for d in dates if d>="2026-09-02"]
    root=OUT/"range_fifo_days";root.mkdir(exist_ok=True)
    pending=[d for d in dates if not (root/(d+"_pairs.parquet")).exists()]
    groups={}
    for day in pending:
        r=sources[day]
        groups.setdefault((r["archive"],r["member"]),[]).append(r)
    workload=sorted(groups.items(),key=lambda z:min(r["day"] for r in z[1]))
    for (archive,member),records in workload:
        requests=[{k:r[k] for k in ["key","first_ordinal","last_ordinal","route","records"]} for r in records]
        days_by_key={r["key"]:r["day"] for r in records}
        for key,orderbook in queue.capture_tapes(archive,member,requests,block_records=262144):
            day=days_by_key[key]
            legs,pairs=day_replay(day,base[base.day.eq(day)],orderbook)
            for label,table in [("legs",legs),("pairs",pairs)]:
                dest=root/(day+"_"+label+".parquet")
                tmp=dest.with_suffix(".partial")
                table.to_parquet(tmp,index=False);tmp.replace(dest)
            print("range FIFO",day,len(pairs),flush=True)
    assert all((root/(d+"_pairs.parquet")).exists() for d in dates)
    proof=dict(scope=choice,days=dates,queue_version=queue.VERSION,queue_sha=receipt["queue_sha"],
         source_files=[sources[d] for d in dates],delivery_latency_ns=LAT,
         queue_placement_after_same_timestamp=True,strict_cancel_not_including_ack=True)
    (OUT/("poi_range_fifo_"+choice+"_sources.json")).write_text(json.dumps(proof,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--scope",choices=["september","all"],default="september")
    run(parser.parse_args().scope)
