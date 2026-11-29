"""Native market schedules and true 1/2-oz depth for the original GRU's four replay weeks."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import orjson
import pandas as pd
from numba import njit

from experiments.landmark_level_routes.paths import LAT,NS,index_at
from experiments.sixhour_lab.legacy import SCRATCH
from experiments.sixhour_lab.legacy_gc import day_tape
from experiments.adaptive_poi_route.build import catalog
from ..source import OUT
from ..spot_native import DEST as NATIVE,materialize
from ..spot_recover import LEGACY,sources
from ..spot_packets import walk as walk_python

sys.path.insert(0,str(LEGACY))
from opportunity_xau_quotes_v1 import complete_batches
from recover_ctrader_l2_week_v1 import states,update_one,best,walk

DEST=OUT/"gru_spot"
WEEKS=("2026-07-27","2026-08-03","2026-08-10","2026-08-31")
POLICIES=("enriched_adaptive","enriched_frozen","core_frozen","bb_mechanical","always_flat","always_long","always_short")
RUN=SCRATCH/"seed31_oneway0.1"


def commands(model,run=RUN):
    dfs=[]
    for week in WEEKS:
        f=pd.read_parquet(run/"weeks"/week/(model+"_decisions.parquet"))
        dfs.append(f.assign(week=week))
    x=pd.concat(dfs,ignore_index=True)
    x["day"]=pd.to_datetime(x.available_ms,unit="ms",utc=True).dt.strftime("%Y-%m-%d")
    assert x.available_ms.is_unique and x.available_ms.is_monotonic_increasing
    return x


def grid():
    cmd=commands("enriched_adaptive")
    c=catalog()
    c.update({r["date"]:r for r in json.loads((OUT/"inputs/contract_census.json").read_text())})
    rows=[];gc=[]
    for day,x in cmd.groupby("day"):
        week=x.week.iat[0]
        book,depth,_=materialize(NATIVE/week,day)
        raw,t,b,a,seg=book
        for epoch_ms in x.available_ms:
            row=dict(week=week,day=day,available_ms=epoch_ms)
            for label,stamp in (("decision",epoch_ms*1_000_000),("fill",epoch_ms*1_000_000+LAT)):
                i=index_at(raw,t,seg,stamp)
                if i<0:continue
                row.update({label+"_source_ns":int(t[i]),label+"_segment":int(seg[i]),label+"_age_ms":(stamp-t[i])/1e6,
                            label+"_bid":b[i]/10.,label+"_ask":a[i]/10.,label+"_one_bid":depth[i,0],label+"_one_ask":depth[i,1]})
            rows.append(row)
        if day in c:
            market=day_tape(day,c[day],x.available_ms.to_numpy(np.int64))
            market=market.drop(columns=["day"]).rename(columns={k:"gc_"+k for k in market if k not in ("day","available_ms")})
            market["gc_route_known"]=market.available_ms.to_numpy()*1_000_000>=int(c[day]["selection_available_ns"])
            gc.append(market)
    # Nullable integers preserve true ns when some requests have no supported quote.
    clock=pd.DataFrame({k:pd.array([r.get(k) for r in rows],dtype="Int64") for k in ("decision_source_ns","fill_source_ns")})
    result=pd.DataFrame(rows).drop(columns=clock.columns).join(clock)
    return result.merge(pd.concat(gc,ignore_index=True),on="available_ms",how="left",validate="one_to_one")


@njit
def targeted(ts,ids,bids,asks,sizes,actions,needed,containers,stream):
    orders,levels,counts=containers
    snapshot=np.full((len(needed),7),np.nan)
    i=j=0
    while i<len(ts):
        end=i+1
        while end<len(ts) and ts[end]==ts[i]:end+=1
        now=ts[i];gap=now-stream[0] if stream[0] else 0
        nb=na=dd=overlap=0
        for k in range(i,end):
            if actions[k]==1:
                if bids[k]>0 and asks[k]==0:nb+=1
                if asks[k]>0 and bids[k]==0:na+=1
                if ids[k] in orders:overlap+=1
            elif actions[k]==-1:dd+=1
        if stream[3]==0 and dd==0 and nb>0 and na>0:
            stream[1]=nb;stream[2]=na;stream[3]=1
        if stream[0]>0 and gap>=5*NS and dd==0 and overlap==0 and len(orders)>0 and nb>=stream[1] and na>=stream[2] and min(nb,na)>0:
            orders.clear();levels.clear();stream[4]+=1
        update_one(ids,bids,asks,sizes,actions,i,end,now,orders,levels,counts)
        if j<len(needed) and needed[j]==now:
            bid,ask=best(levels)
            snapshot[j,0]=bid/1e5;snapshot[j,1]=ask/1e5
            snapshot[j,2]=walk(levels,1,100)/1e5;snapshot[j,3]=walk(levels,-1,100)/1e5
            snapshot[j,4]=walk(levels,1,200)/1e5;snapshot[j,5]=walk(levels,-1,200)/1e5
            snapshot[j,6]=stream[4]
            j+=1
        stream[0]=now;i=end
    assert j==len(needed)
    return snapshot


COLS=["bid","ask","one_bid","one_ask","two_bid","two_ask","epoch"]


def flat(week,wanted):
    files=sources()[week];assert len(files)==1
    source=files[0]
    native=json.loads((NATIVE/week/"receipt.json").read_text())
    with source.open("rb") as stream:assert hashlib.file_digest(stream,"sha256").hexdigest()==native["files"][0]["sha256"]
    state=states();memory=np.zeros(5,np.int64);blocks=[]
    for batch in complete_batches(source,250_000):
        ts=batch[0]
        lo,hi=np.searchsorted(wanted,[ts[0],ts[-1]],"left")
        hi+=int(hi<len(wanted) and wanted[hi]==ts[-1])
        block=targeted(*batch,wanted[lo:hi],state,memory)
        if len(block):blocks.append(pd.DataFrame(block,columns=COLS).assign(source_ns=wanted[lo:hi]))
        if ts[-1]>=wanted[-1]:break
    return pd.concat(blocks,ignore_index=True)


def walk_amount(levels,buy,needed):
    total=0;left=needed
    for price in sorted(levels,reverse=not buy):
        q=min(left,levels[price]);left-=q;total+=price*q
        if left==0:return total/needed/1e5
    return np.nan


def packets(week,wanted):
    receipt=json.loads((NATIVE/week/"receipt.json").read_text())
    targets=set(map(int,wanted));results={};epoch=None;seq=high=0;orders={};levels=[{},{}]
    for source in receipt["files"]:
        path=Path(source["path"]);digest=hashlib.sha256()
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line);p=orjson.loads(line)
                assert p["event_seq"]==seq+1;seq=p["event_seq"]
                if p["connection_seq"]!=epoch:epoch=p["connection_seq"];orders.clear();levels=[{},{}]
                high=max(high,p["collector_recv_ns"])
                for q in p["new_quotes_raw"]:
                    side=int((q["ask"] or 0)>0);price=q["ask"] if side else q["bid"];size=q["size"] or 0
                    assert q["id"] not in orders and price>0 and size>=0
                    orders[q["id"]]=(side,price,size)
                    if size:levels[side][price]=levels[side].get(price,0)+size
                for key in p["deleted_quote_ids_raw"]:
                    side,price,size=orders.pop(key)
                    if size:
                        levels[side][price]-=size
                        if levels[side][price]==0:del levels[side][price]
                if high in targets:
                    bids,asks=levels
                    results[high]=[max(bids,default=0)/1e5,min(asks,default=0)/1e5,
                                   walk_amount(bids,False,100),walk_amount(asks,True,100),
                                   walk_amount(bids,False,200),walk_amount(asks,True,200),epoch]
        assert digest.hexdigest()==source["sha256"]
    frame=pd.DataFrame.from_dict(results,orient="index",columns=COLS)
    frame.index.name="source_ns"
    return frame.reset_index()


def run():
    DEST.mkdir(exist_ok=True)
    schedule=DEST/"schedule_base.parquet"
    if not schedule.exists():grid().to_parquet(schedule,index=False,compression="zstd")
    f=pd.read_parquet(schedule)
    for week,g in f.groupby("week"):
        result=DEST/(week+"_depth.parquet")
        if not result.exists():
            requested=np.sort(g.fill_source_ns.dropna().unique().astype(np.int64))
            snap=(packets if week=="2026-08-10" else flat)(week,requested)
            assert snap.source_ns.is_unique and set(snap.source_ns)==set(requested)
            ref=g.dropna(subset=["fill_source_ns"]).merge(snap,left_on="fill_source_ns",right_on="source_ns",validate="many_to_one")
            for k in COLS[:4]:np.testing.assert_allclose(ref["fill_"+k],ref[k],rtol=0,atol=1e-7,equal_nan=True)
            assert np.all(snap.two_bid.dropna()<=snap.one_bid.reindex(snap.two_bid.dropna().index)+1e-7)
            assert np.all(snap.two_ask.dropna()>=snap.one_ask.reindex(snap.two_ask.dropna().index)-1e-7)
            snap.to_parquet(result,index=False,compression="zstd");print(week,len(snap),flush=True)
    depth=pd.concat([pd.read_parquet(DEST/(w+"_depth.parquet")) for w in WEEKS],ignore_index=True)
    transfer=f.merge(depth[["source_ns","two_bid","two_ask"]],left_on="fill_source_ns",right_on="source_ns",how="left",validate="many_to_one")
    transfer.to_parquet(DEST/"schedule.parquet",index=False,compression="zstd")


if __name__=="__main__":run()
