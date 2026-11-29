"""Three later raw GCZ6 dates, using a separate frozen range organizer."""
import heapq
import json
import struct
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import databento_dbn
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import zstandard
from numba import njit

from spectrum.core.vendor.glbx_dbn import GlbxZipMboSource
from spectrum.core.adapter import records_from_block
from spectrum.core.vendor.l3_v2 import L3EventEngineV2


OUTPUT = Path("research_results/poi_persistence/transfer")
ARCHIVE = Path("data/raw/GLBX-20261124-WEVYPW8KX8.zip")
PREVIOUS = Path("data/raw/GLBX-20260902-AHVTK4GAWB-Aug-1-Sep-2_2026.zip")
REFERENCE = Path("data/derived/full_mbo_v1/market/member_036/capture_046000/quotes.parquet")
NS = 10**9
LATENCY = NS//10
PUBLISHER = 1
INSTRUMENT = 41271
PACK = np.dtype([("ts","i8"),("oid","u8"),("price","i8"),("qty","i8"),("seq","i8"),
                 ("act","u1"),("side","u1"),("flags","u1")])


@njit(cache=True)
def book(raw):
    # The source resets replace the full resting state. Only A/C/M mutate size.
    orders = {np.uint64(0):(np.int64(0),np.int64(0))}
    levels = {np.int64(0):np.int64(0)}
    orders.clear()
    levels.clear()
    bids = [np.int64(0)]
    asks = [np.int64(0)]
    bids.clear()
    asks.clear()
    count = np.count_nonzero(raw["flags"] & 128)
    result = np.zeros((count, 6), np.int64)
    k = 0
    seq = 0
    ready = False
    snapshot = False
    epoch = 0
    for i in range(len(raw)):
        r = raw[i]
        a, side, flags = r["act"], r["side"], r["flags"]
        oid, qty, p = r["oid"], r["qty"], r["price"]
        if a == 82:  # R
            orders.clear()
            levels.clear()
            asks.clear()
            bids.clear()
            epoch += 1
            snapshot = bool(flags & 32)
            ready = not snapshot
            seq = 0
        if flags & 4 or (not flags & 32 and r["seq"] and r["seq"] < seq and a != 82):
            raise ValueError("unexpected native book-quality or sequence fault")
        if a != 82 and not flags & 32 and r["seq"]:
            seq = r["seq"]
        if flags & 32:
            snapshot = True
            ready = False
        if a in (65,67,77):  # A, C, M
            if flags & 64 or p<=0 or p==9223372036854775807 or side not in (65,66):
                raise ValueError("unsupported resting field")
            signed = p if side==65 else -p
            prior, old = orders.get(oid, (np.int64(0),np.int64(0)))
            if a==65 and (old or qty<=0):
                raise ValueError("duplicate/empty add")
            if a==67:
                if not old or qty>old:
                    raise ValueError("unknown or excess cancel")
                levels[prior] -= qty
                if old>qty:
                    orders[oid] = (prior,old-qty)
                else:
                    del orders[oid]
            else:
                if a==77 and old and ((prior>0)!=(signed>0)):
                    raise ValueError("side modification")
                if old:
                    levels[prior] -= old
                    del orders[oid]
                if qty:
                    orders[oid] = (signed,qty)
                    if signed not in levels or levels[signed]==0:
                        if signed>0:
                            heapq.heappush(asks,signed)
                        else:
                            heapq.heappush(bids,signed)
                    levels[signed] = levels[signed]+qty if signed in levels else qty
                elif not old:
                    raise ValueError("unseen zero modify")
        elif a not in (82,70,84,78):
            raise ValueError("unexpected event")
        if flags & 128:
            if snapshot:
                ready = True
                snapshot = False
            while asks and levels[asks[0]] == 0:
                heapq.heappop(asks)
            while bids and levels[bids[0]] == 0:
                heapq.heappop(bids)
            result[k,0],result[k,5] = r["ts"],epoch
            if ready and not snapshot and not flags & 8 and asks and bids and -bids[0]<asks[0]:
                result[k,1],result[k,2] = -bids[0],asks[0]
                result[k,3],result[k,4] = levels[bids[0]],levels[asks[0]]
            k += 1
    return result


def rebuild(path, day):
    member = "glbx-mdp3-"+day.replace("-","")+".mbo.dbn.zst"
    with ZipFile(path) as z:
        hashes = {row["filename"]:row["hash"] for row in json.loads(z.read("manifest.json"))["files"]}
        with z.open(member) as compressed, zstandard.ZstdDecompressor().stream_reader(compressed) as stream:
            h=stream.read(8)
            meta=databento_dbn.Metadata.decode(h+stream.read(struct.unpack_from("<I",h,4)[0]))
        mapping = meta.mappings["GCZ6"]
        current=[row for row in mapping if str(row["start_date"])<=day<str(row["end_date"])]
        assert len(current)==1 and int(current[0]["symbol"])==INSTRUMENT
    parts = []
    channel=None
    prefix=[]
    source=GlbxZipMboSource(path,member)
    for block in source:
        rows=block[(block["publisher_id"]==PUBLISHER) & (block["instrument_id"]==INSTRUMENT)]
        if not len(rows):
            continue
        if channel is None:
            assert rows[0]["action"]==b"R" and rows[0]["flags"]&32
            channel=int(rows[0]["channel_id"])
            route=(PUBLISHER,INSTRUMENT,channel)
            engine=L3EventEngineV2(publisher_id=PUBLISHER,instrument_id=INSTRUMENT,channel_id=channel)
            for r in islice(records_from_block(block,route),30_000):
                event=engine.append(r)
                if event is not None:
                    b=event.book
                    prefix.append((event.available_at_ns,b.best_bid_nano,b.best_ask_nano,b.bid_size_l1,b.ask_size_l1))
        assert (rows["channel_id"]==channel).all()
        data=np.empty(len(rows),dtype=PACK)
        for key,name in (("ts","ts_recv"),("oid","order_id"),("price","price"),("qty","size"),
                         ("seq","sequence"),("flags","flags")):
            data[key]=rows[name]
        data["act"]=rows["action"].view("u1")
        data["side"]=rows["side"].view("u1")
        parts.append(data)
    assert "sha256:"+source.compressed_sha256 == hashes[member]
    raw=np.concatenate(parts)
    del parts
    assert raw["act"][0]==82 and raw["flags"][0]&32 and raw["flags"][-1]&128
    q=book(raw)
    assert (np.diff(q[:,0])>=0).all()
    assert len(prefix)>500 and np.array_equal(q[:len(prefix),:5],np.array(prefix,dtype=np.int64))
    receipt=dict(day=day,symbol="GCZ6",route=[PUBLISHER,INSTRUMENT,channel],member=member,sha256=source.compressed_sha256,
                 input_count=source.record_count,route_count=len(raw),groups=len(q),
                 valid_groups=int(np.count_nonzero(q[:,1])),resets=int(np.sum(raw["act"]==82)),
                 v2_prefix_groups_matched=len(prefix))
    return q,receipt


def reference_check():
    q, info=rebuild(PREVIOUS,"2026-09-01")
    fields=["available_ns","bid_nano","ask_nano","bid_size","ask_size"]
    ref=pq.read_table(REFERENCE,columns=fields)
    assert ref.num_rows==len(q)
    # The legacy pilot does not use the opening snapshot, and its quality rules
    # apply a 15-second gap segmentation. Check native published fields in-session.
    start=pd.Timestamp("2026-09-01 08:00",tz="Europe/London").value
    end=pd.Timestamp("2026-09-01 16:10",tz="America/New_York").value
    i,j=q[:,0].searchsorted([start,end])
    for k,field in enumerate(fields):
        assert np.array_equal(q[i:j,k],ref[field].slice(i,j-i).to_numpy()),field
    info["matched_native_groups"]=int(j-i)
    return info


class Day:
    def __init__(self,q):
        # Latest publication on an equal receive timestamp, with ambiguous groups censored.
        t=q[:,0]
        begin=np.r_[0,np.flatnonzero(np.diff(t))+1]
        end=np.r_[begin[1:]-1,len(t)-1]
        self.t,self.bid,self.ask,self.bq,self.aq,epoch=q[end].T
        valid=np.logical_and.reduceat(q[:,1]>0,begin) & (q[begin,5]==epoch)
        new=np.r_[True,(np.diff(self.t)>2*NS)|(epoch[1:]!=epoch[:-1])|~valid[1:]|~valid[:-1]]
        self.seg=np.where(valid,new.cumsum(),-1)

    def samples(self, times):
        ix=self.t.searchsorted(times,"right")-1
        valid=(ix>=0)&(self.seg[ix]>=0)&(times-self.t[ix]<=2*NS)
        mid=(self.bid[ix]+self.ask[ix])/(2*NS)
        return np.where(valid,mid,np.nan),self.seg[ix]

    def position(self,side,stamp,r,deadline,epoch,qty):
        start=int(self.t.searchsorted(stamp+LATENCY))
        if start>=len(self.t) or self.t[start]>=deadline or self.t[start]-stamp>NS or self.seg[start]!=epoch:
            return np.nan,-1,"unknown"
        px=(self.ask if side==1 else self.bid)[start]/NS
        depth=(self.aq if side==1 else self.bq)[start]
        if depth<qty:
            return np.nan,-1,"unknown"
        last=int(self.t.searchsorted(deadline))
        exit_prices=self.bid if side==1 else self.ask
        displacement=side*(exit_prices[start:last]/NS-px)
        hits=np.flatnonzero((displacement<=-r+1e-8)|(displacement>=2*r-1e-8))
        reason="timer"
        due=deadline
        trigger=deadline-LATENCY
        if len(hits):
            j=hits[0]
            if self.t[start+j]+LATENCY<deadline:
                trigger=self.t[start+j]
                due=trigger+LATENCY
                reason="stop" if displacement[j]<0 else "target"
        end=int(self.t.searchsorted(due))
        if end>=len(self.t) or self.seg[end]!=epoch or self.t[end]-trigger>NS:
            return np.nan,-1,"unknown"
        available=(self.bq if side==1 else self.aq)[end]
        if available<qty:
            return np.nan,-1,"unknown"
        return float(qty*side*(exit_prices[end]/NS-px)),int(self.t[end]),reason


def campaigns(data,date):
    opened=pd.Timestamp(date+" 08:00",tz="Europe/London").value
    close=pd.Timestamp(date+" 16:00",tz="America/New_York").value
    rows=[]
    rules=("oneshot","blind_retry","blind_reverse","blind_2x","semantic","inverted")
    for ts in range(opened,close,900*NS):
        row=dict(day=date,ts=ts,initial="inactive",state="none",side=0)
        rows.append(row)
        row.update({rule:0. for rule in rules})
        past,segments=data.samples(ts+np.arange(-299,1)*NS)
        if not np.isfinite(past).all() or np.any(segments!=segments[-1]):
            row["initial"]="unsupported_origin"
            continue
        low,high=past[-60:].min(),past[-60:].max()
        width=high-low
        i=data.t.searchsorted(ts,"right")-1
        if width>np.ptp(past)*.6+1e-8 or width<max(.30,2*(data.ask[i]-data.bid[i])/NS)-1e-8:
            continue
        row["initial"]="no_touch"
        row["width"]=width
        row["risk"]=risk=max(.3,.5*width)
        later,segs=data.samples(ts+np.arange(1,61)*NS)
        previous=past[-1]
        for j,price in enumerate(later):
            if not np.isfinite(price) or segs[j]!=segments[-1]:
                row["initial"]="unknown"
                row.update({rule:np.nan for rule in rules})
                break
            side=1 if price<=low+1e-8 else (-1 if price>=high-1e-8 else 0)
            new_touch=low+1e-8<previous<high-1e-8
            previous=price
            if not (new_touch and side):
                continue
            when=ts+(j+1)*NS
            deadline=ts+300*NS
            cash,done,why=data.position(side,when,risk,deadline,segs[j],1)
            row.update(side=side,initial=why,decision_ns=when,first_end_ns=done)
            row.update({rule:cash for rule in rules})
            if why!="stop":
                break
            remaining=3*risk+min(0.,cash)
            row["blind_double_qty"]=max(0,min(2,int(np.floor((remaining+1.e-8)/risk))))
            def act(direction,cut,qty):
                size=max(0,min(qty,int(np.floor((remaining+1.e-8)/risk))))
                return cash+data.position(direction,cut,risk,deadline,segs[j],size)[0] if size and cut+LATENCY<deadline else cash
            for rule,sgn,size in (("blind_retry",side,1),("blind_reverse",-side,1),("blind_2x",side,2)):
                row[rule]=act(sgn,done,size)
            wall=low if side==1 else high
            margin=max(.1,.15*width)
            times=np.arange((done//NS+1)*NS,min(deadline-LATENCY,done+60*NS)+1,NS,dtype=np.int64)
            sample,group=data.samples(times)
            streak,prev=0,0
            for h,mid in enumerate(sample):
                if group[h]!=segs[j] or not np.isfinite(mid):
                    row["state"]="unknown_confirmation"
                    row["semantic"]=row["inverted"]=np.nan
                    break
                relative=(mid-wall)*side
                label=1 if relative>=margin-1e-8 else (-1 if relative<=-margin+1e-8 else 0)
                streak=streak+1 if label==prev else 1
                prev=label
                if label and streak>=3:
                    row["state"]="reclaim" if label==1 else "accept"
                    row["confirmation_ns"]=times[h]
                    row["semantic"]=act(side*label,times[h],1)
                    row["inverted"]=act(-side*label,times[h],1)
                    break
            break
    return rows


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    reference=reference_check()
    print("matched reference",reference,flush=True)
    records,receipts=[],[]
    for day in ("2026-09-02","2026-09-03","2026-09-04"):
        q,receipt=rebuild(ARCHIVE,day)
        records.extend(campaigns(Day(q),day))
        receipts.append(receipt)
        print(day,receipt,flush=True)
    bank=pd.DataFrame(records)
    bank.to_parquet(OUTPUT/"campaigns.parquet",index=False)
    aggregated=[]
    for date,frame in list(bank.groupby("day"))+[("all",bank)]:
        for rule in ("oneshot","blind_retry","blind_reverse","blind_2x","semantic","inverted"):
            aggregated.append(dict(date=date,rule=rule,anchors=len(frame),touches=frame.side.ne(0).sum(),
                              unknown=frame[rule].isna().sum(),net_known=frame[rule].sum(),
                              incremental_known=(frame[rule]-frame.oneshot).sum(),
                              wins=(frame[rule]>0).sum(),worst=frame[rule].min()))
    pd.DataFrame(aggregated).to_csv(OUTPUT/"totals.csv",index=False)
    comparisons=[]
    for rule in ("oneshot","blind_retry","blind_reverse","blind_2x","semantic","inverted"):
        paired=bank.dropna(subset=["semantic",rule])
        comparisons.append(dict(control=rule,n=len(paired),semantic_minus_control=(paired.semantic-paired[rule]).sum(),
                               planned_loss_exceeded=int((bank[rule]<-3*bank.risk-1e-8).sum())))
    pd.DataFrame(comparisons).to_csv(OUTPUT/"matched.csv",index=False)
    receipt=dict(reference=reference,days=receipts,
                 states={str(k):int(v) for k,v in bank.groupby(["initial","state"]).size().items()})
    (OUTPUT/"audit.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
