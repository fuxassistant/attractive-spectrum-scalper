"""A flat, two-sided post-only range game with FIFO evidence and delayed cancellation."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.poi_route_risk.prepare import CACHE, NS, ROOT, clock, quotes
from spectrum.market import queue
from .data import OUT


TTL = 60*NS
GAME = 300*NS
LATENCIES = (100_000_000,250_000_000)
TICK = 100_000_000


def settle_entry(bid, ask, latency):
    """A leg tuple describes the first fill, censoring, or known absence of a fill."""
    sides = [(1,bid),(-1,ask)]
    fills = sorted(((v[1],s) for s,v in sides if v[0]=="fill"))
    missing = [v[1] for _,v in sides if v[0]=="unknown"]
    if not fills:
        return ("unknown" if missing else "empty"),0,-1,-1
    first, side = fills[0]
    if missing and min(missing)<=first+latency:
        return "unknown",side,first,-1
    if len(fills)==2 and fills[1][0]<=first+latency:
        return "both",side,first,fills[1][0]
    return "single",side,first,-1


def market_exit(t, mark, active, stop, target, side, deadline, latency, adverse_confirmation=None):
    """Single continuous native segment; entry quote can still stand when protection activates."""
    first = t.searchsorted(active,"right")-1
    if first<0 or t[-1]<active:
        return "unknown",-1,np.nan
    last = t.searchsorted(deadline)
    segment = mark[first:last]
    exits = np.flatnonzero(((segment-stop)*side<=1.e-8)|((segment-target)*side>=-1.e-8))
    kind, due, trigger = "timer", deadline, deadline
    if len(exits):
        j=first+exits[0]
        hit=max(int(t[j]),active)
        if hit+latency<deadline:
            trigger, due = hit,hit+latency
            kind="stop" if (mark[j]-stop)*side<=1.e-8 else "target"
    if adverse_confirmation is not None:
        new_trigger=max(active,adverse_confirmation)
        if new_trigger<trigger and new_trigger+latency<deadline:
            kind,trigger,due="expansion_exit",new_trigger,new_trigger+latency
    k=t.searchsorted(due)
    if k==len(t) or t[k]-trigger>NS:
        return "unknown",-1,np.nan
    return kind,int(t[k]),float(mark[k])


def extract_day(source, rows, tape):
    day=source["date"]
    raw_clock=pq.read_table(ROOT/"market"/source["key"]/"quotes.parquet",columns=["available_ns"])["available_ns"].to_numpy()
    last_record=np.flatnonzero((tape["flags"]&128)!=0)
    assert last_record[-1]==len(tape["ts"])-1 and np.array_equal(raw_clock,tape["ts"][last_record])
    tape["ts"]=np.repeat(raw_clock,np.diff(np.r_[-1,last_record]))
    # After expiry no future MBO messages can prove a working limit; retain one later full group.
    cut=raw_clock.searchsorted(rows.visit_ns.max()+TTL+max(LATENCIES),"right")
    stop=last_record[min(cut,len(raw_clock)-1)]+1
    tape={k:v[:stop] for k,v in tape.items()}
    t,bid,ask,seg,_=quotes(source)
    bell=clock(day,"17:00","America/New_York")
    ends=np.r_[np.flatnonzero(np.diff(seg))+1,len(t)]
    requests=[]
    legs={}
    base=[]
    for r in rows.itertuples():
        now=int(r.visit_ns)
        i=t.searchsorted(now,"right")-1
        assert seg[i]==r.seg and abs((int(ask[i])+int(bid[i]))/(2*NS)-r.mid)<1.e-7
        support=min(int(ends[ends.searchsorted(i,"right")]),int(t.searchsorted(bell)))
        low=(int(round(r.low*NS))//TICK)*TICK
        high=((int(round(r.high*NS))+TICK-1)//TICK)*TICK
        for lat in LATENCIES:
            key=(r.episode_id,lat)
            arrival=now+lat
            expiry=arrival+TTL
            j=t.searchsorted(arrival,"right")-1
            allow=r.width+1.e-8>=max(.30,2*(ask[i]-bid[i])/NS) and t[i]>=now-NS
            item=dict(date=day,split=r.split,selected=r.selected,episode_id=r.episode_id,
                      visit_ns=now,latency_ms=lat//1_000_000,low=low/NS,high=high/NS,width=r.width,
                      spread=(ask[i]-bid[i])/NS,eligible=allow,seg=r.seg,support_end_ns=int(t[support-1]))
            base.append((item,i,support,lat))
            if not allow:
                continue
            for side,limit in ((1,low),(-1,high)):
                legkey=(*key,side)
                if arrival>t[support-1] or t[j]<arrival-NS:
                    legs[legkey]=("unknown",arrival,"arrival_unknown",-1)
                elif (side==1 and limit>=ask[j]) or (side==-1 and limit<=bid[j]):
                    legs[legkey]=("empty",arrival,"post_reject",0)
                else:
                    requests.append((legkey,arrival+1,side,limit,expiry,int(t[support-1])))
    if requests:
        cols=np.asarray([q[1:5] for q in requests],np.int64).T
        status,fill,kind,ahead=queue.probe(tape,*cols)
        queue.check_fill_proofs(tape,*cols[:3],status,fill)
        for (key,arr,side,limit,expiry,until),st,when,proof,size in zip(requests,status,fill,kind,ahead):
            if st==queue.FILLED and when<=until:
                outcome="fill",int(when),queue.KIND[proof],int(size)
            elif until<expiry or st in (queue.CENSORED,queue.UNPLACED):
                unknown=min(until+1,int(when) if when>0 else until+1)
                outcome="unknown",unknown,"support_unknown",int(size)
            else:
                outcome="empty",expiry,"expired",int(size)
            legs[key]=outcome
    records=[]
    for item,i,right,lat in base:
        now=item["visit_ns"]
        key=(item["episode_id"],lat)
        empty=("empty",now,"ineligible",0)
        a=legs.get((*key,1),empty)
        b=legs.get((*key,-1),empty)
        state,side,first,other=settle_entry(a,b,lat)
        pnl=0. if state=="empty" else np.nan
        end=min(max(a[1],b[1]),now+TTL+lat)
        reason=state
        paid=exit_px=markout=np.nan
        if first>=0:
            paid=item["low"] if side==1 else item["high"]
        if state=="both":
            exit_px=item["high"] if side==1 else item["low"]
            end=other
            pnl=(exit_px-paid)*side
        elif state=="single":
            goal=item["high"] if side==1 else item["low"]
            bound=paid-side*max(.30,.5*item["width"])
            j=t.searchsorted(first,"right")-1
            mark=(bid if side==1 else ask)[j:right]/NS
            reason,end,exit_px=market_exit(t[j:right],mark,first+lat,bound,goal,side,now+GAME,lat)
            pnl=(exit_px-paid)*side
        if first>=0 and first+10*NS<=item["support_end_ns"]:
            j=t.searchsorted(first+10*NS,"right")-1
            markout=side*((int(bid[j])+int(ask[j]))/(2*NS)-paid)
        records.append(dict(item,status=state,side=side,fill_ns=first,paid=paid,exit_ns=end,exit_px=exit_px,
                            reason=reason,pnl=pnl,markout10=markout,buy_proof=a[2],sell_proof=b[2],
                            buy_stamp=a[1],sell_stamp=b[1],ahead_buy=a[3],ahead_sell=b[3]))
    return pd.DataFrame(records)


def run_member(job):
    member,days,rows,folder=job
    req=[]
    for s in days:
        meta=json.loads((ROOT/"market"/s["key"]/"manifest.json").read_text())["input"]
        req.append(dict(key=s["date"],**{k:meta[k] for k in ("first_ordinal","last_ordinal","route","records")}))
    sources={s["date"]:s for s in days}
    for date,tape in queue.capture_tapes(member["archive"],member["member"],req,block_records=262144):
        fills=extract_day(sources[date],rows[rows.date.eq(date)],tape)
        dest=folder/(date+".parquet")
        partial=dest.with_suffix(".partial")
        fills.to_parquet(partial,index=False)
        partial.replace(dest)
    return member["key"],len(days)


def main(workers, resume):
    origins=pd.read_parquet(OUT/"origins.parquet").query("split!='train'")
    folder=OUT/"fifo_days"
    folder.mkdir(parents=True,exist_ok=True)
    members={x["key"]:x for x in json.loads((ROOT/"run_config.json").read_text())["members"]}
    sources=json.loads((CACHE.parent/"sources.json").read_text())
    groups={}
    dates=set(origins.date)
    for s in sources:
        if s["date"] in dates and not (resume and (folder/(s["date"]+".parquet")).exists()):
            groups.setdefault(s["key"].split("/")[0],[]).append(s)
    jobs=[(members[k],days,origins[origins.date.isin([s["date"] for s in days])],folder) for k,days in groups.items()]
    with ProcessPoolExecutor(workers) as executor:
        for member,count in executor.map(run_member,jobs):
            print(member,count,flush=True)
    out=pd.concat([pd.read_parquet(folder/(date+".parquet")) for date in sorted(dates)],ignore_index=True)
    assert len(out)==len(origins)*len(LATENCIES) and not out.duplicated(["episode_id","latency_ms"]).any()
    out.to_parquet(OUT/"fills.parquet",index=False)
    print("Finished native FIFO replay",len(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--resume",action="store_true",help="Reuse days from an identical run.")
    args=p.parse_args()
    main(args.workers,args.resume)
