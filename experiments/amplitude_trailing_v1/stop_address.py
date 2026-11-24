"""Signed raw order and trade quantities at frozen stop addresses and predeclared controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from spectrum.market.queue import capture_tapes
from experiments.amplitude_oracle_v1 import episodes
from .address_data import TICK,message_windows
from .build import HERE,sha256,write_json

NS=1_000_000_000
WINDOWS=[("5s",5,0),("20s",20,0),("prior",60,40)]


@njit(cache=True)
def dwells(ts,mid,segments,clocks,prices):
    result=np.full((len(clocks),prices.shape[1],3),np.nan)
    for k in range(len(clocks)):
        gate=clocks[k];end_idx=np.searchsorted(ts,gate,"right")-1
        if end_idx<0 or segments[end_idx]<0:continue
        for h in range(3):
            back=(5,20,60)[h];off=(0,0,40)[h]
            start=gate-back*NS;end=gate-off*NS
            i=np.searchsorted(ts,start,"right")-1
            if i<0 or segments[i]!=segments[end_idx]:continue
            dur=np.zeros(prices.shape[1])
            now=start
            while now<end:
                finish=end if i+1==len(ts) else min(end,ts[i+1])
                if finish>now:
                    for addr in range(len(dur)):
                        if abs(mid[i]-prices[k,addr])<=TICK+1.:
                            dur[addr]+=(finish-now)/(end-start)
                    now=finish
                i+=1
            result[k,:,h]=dur
    return result


def oriented_features(events,dwell,sides,name,win):
    buy,sell,unknown,bid_fill,ask_fill,bid_add,ask_add,bid_c,ask_c,m=events.T
    known=np.isfinite(dwell)
    def mk(v):return np.where(known,v,np.nan)
    gross=buy+sell+unknown
    defense_add=np.where(sides==1,bid_add,ask_add)
    defense_c=np.where(sides==1,bid_c,ask_c)
    defense_f=np.where(sides==1,bid_fill,ask_fill)
    other_add=np.where(sides==1,ask_add,bid_add)
    other_c=np.where(sides==1,ask_c,bid_c)
    other_f=np.where(sides==1,ask_fill,bid_fill)
    return {f"{name}_{win}_{col}":mk(x) for col,x in dict(
        dwell=dwell,trade_log=np.log1p(gross),trade_imb=sides*(buy-sell)/(1+gross),
        trade_unknown=unknown/(1+gross),defense_A=np.log1p(defense_add),
        defense_C=np.log1p(defense_c),defense_F=np.log1p(defense_f),
        relative_AC=(defense_add-defense_c-other_add+other_c)/(1+defense_add+defense_c+other_add+other_c),
        relative_F=(defense_f-other_f)/(1+defense_f+other_f),M_count=np.log1p(m)).items()}


def collect(record,tape,study,stop,delayed,out):
    date=record["entry"]["selection"]["date"]
    breach=pd.read_parquet(stop/"days"/date/"states.parquet",columns=["entry_id","origin_id","breach_ns","side"])
    breach=breach.rename(columns={"breach_ns":"gate_ns"});breach["delay_s"]=0
    checks=pd.read_parquet(delayed/"days"/date/"states.parquet",columns=["entry_id","origin_id","active","delay_s","side","observation_ns"])
    checks=checks[checks.active==1].rename(columns={"observation_ns":"gate_ns"}).drop(columns="active")
    q=pd.concat([breach,checks],ignore_index=True).merge(pd.read_parquet(study/"days"/date/"entries.parquet",
            columns=["entry_id","stop_level"]),on="entry_id",validate="m:1").sort_values(["entry_id","delay_s"])
    d=episodes.load_native(date)
    clocks=q.gate_ns.to_numpy(np.int64)
    ix=np.searchsorted(d.t_ns,clocks,"right")-1
    if np.any(ix<0) or np.any(d.segment[ix]<0):raise ValueError("Unsupported source decision")
    last=np.flatnonzero(tape["flags"]&128)
    if len(last)!=len(d.t_ns) or last[-1]!=len(tape["flags"])-1 or not np.array_equal(tape["ts"][last],d.t_ns):
        raise ValueError(f"Native BBO vs raw published event clocks mismatch on {date}")
    pub=np.repeat(d.t_ns,np.diff(np.r_[-1,last]))
    side=q.side.to_numpy()
    center=(d.bid[ix]+d.ask[ix])/2
    stop_ticks=np.rint(q.stop_level.to_numpy()*10).astype("int64")
    mirror=np.rint(2*center*10-stop_ticks).astype("int64")
    names=["stop","inner","outer","mirror"]
    prices=np.column_stack([stop_ticks,stop_ticks+4*side,stop_ticks-4*side,mirror])*TICK
    messages=tape["price"],tape["action"],tape["side"],tape["size"],tape["flags"]
    msg=message_windows(pub,*messages,clocks,prices)
    # A fixed one-nanosecond offset removes the entire gate timestamp including all tied groups.
    strict=message_windows(pub,*messages,clocks-1,prices[:,:1].copy())
    mid_nano=(d.bid+d.ask)*.5*NS
    duration=dwells(d.t_ns,mid_nano,d.segment,clocks,prices)
    preduration=dwells(d.t_ns,mid_nano,d.segment,clocks-1,prices[:,:1].copy())
    fields={}
    for j,name in enumerate(names+["pre_stop"]):
        events=msg[:,j] if j<len(names) else strict[:,0]
        dt=duration[:,j] if j<len(names) else preduration[:,0]
        for h,(win,_,_) in enumerate(WINDOWS):
            fields.update(oriented_features(events[:,h],dt[:,h],side,name,win))
    dates=q.assign(date=date,mirror_same_tick=mirror==stop_ticks)
    f=pd.concat([dates.reset_index(drop=True),pd.DataFrame(fields)],axis=1)
    p=out/"days"/(date+".parquet");tmp=p.with_suffix(".partial");f.to_parquet(tmp,index=False);tmp.replace(p)
    return dict(date=date,gates=len(q),source=record["key"],file_sha256=sha256(p))


def work(args):
    member,records,study,stop,delayed,out=args
    selected=[];lookup={};done=[]
    for r in records:
        d=r["entry"]["selection"]["date"]
        pp=out/"days"/(d+".parquet")
        if pp.exists():
            n=len(pd.read_parquet(pp,columns=["gate_ns"]))
            done.append(dict(date=d,gates=n,source=r["key"],file_sha256=sha256(pp)))
        else:
            selected.append(dict(key=r["key"],**{k:r["entry"][k] for k in
                                                ("first_ordinal","last_ordinal","route","records")}))
            lookup[r["key"]]=r
    if selected:
        for key,tape in capture_tapes(member["archive"],member["member"],selected,block_records=262144):
            done.append(collect(lookup[key],tape,study,stop,delayed,out))
    return done


def main():
    p=argparse.ArgumentParser();p.add_argument("--study",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2);a=p.parse_args();study,out=a.study,a.out
    stop,delayed=study/"stop_v1",study/"stop_delay_v1"
    dates=json.loads((study/"receipt.json").read_text())["dates"]
    cat=episodes._development_catalog();sources=json.loads((episodes.CATALOG/"run_config.json").read_text())
    members={m["key"]:m for m in sources["members"]}
    batches={}
    for d in dates:
        r=cat[d]
        batches.setdefault(r["entry"]["member_key"],[]).append(r)
    (out/"days").mkdir(parents=True,exist_ok=True)
    protocol=dict(config=json.loads((HERE/"stop_address_protocol.json").read_text()),dates=dates,
                  member_sha256={k:members[k]["sha256"] for k in batches},code_sha256=sha256(Path(__file__)),
                  shared_extractor_sha256=sha256(HERE/"address_data.py"),stop_receipt=sha256(stop/"receipt.json"),
                  delayed_receipt=sha256(delayed/"receipt.json"))
    if (out/"protocol.json").exists() and json.loads((out/"protocol.json").read_text())!=protocol:
        raise ValueError("Address identity differs")
    write_json(out/"protocol.json",protocol)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rr=list(ex.map(work,[(members[k],v,study,stop,delayed,out) for k,v in batches.items()]))
    records=sorted([d for ls in rr for d in ls],key=lambda d:d["date"])
    if [r["date"] for r in records]!=dates:raise ValueError("Incomplete raw extraction")
    write_json(out/"receipt.json",dict(days=records,status="ADDRESS_STATES_BUILT"))


if __name__=="__main__":main()
