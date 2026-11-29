"""Compare the recorded XAUUSD spot sides and positive-size depth quotes on receive-time clocks."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256,write_json

VITIA=Path("D:/TFT Algorithm/Vitia")
DATA=VITIA/"vitia-lean/data/XAUUSD"
INVENTORY=VITIA/"review_20261029/lean_recording_inventory.json"
OUT=Path("research_results/amplitude_trailing_v1/spot_depth_spot_parity_v1")
DATES=("2026-10-26","2026-10-27")
UNIT=100000
GAP=5000
LAGS=(-1000,-500,-250,-100,-50,0,50,100,250,500,1000)
Q_COL=["recv","bid","ask","qb","qa","sb","sa","epoch","valid"]
D_COL=["recv","bid","ask","db","da","all_bid","all_ask","epoch","valid"]


def loads():
    source={r["file"].replace("\\","/"):r for r in json.loads(INVENTORY.read_text())["files"]}
    hashes={}
    for day in DATES:
        for name in ("quotes.csv","depth.csv","events.csv"):
            key=day+"/"+name;p=DATA/key
            if not p.exists():
                if key in source or name!="events.csv":raise FileNotFoundError(key)
                continue
            h=sha256(p)
            if h!=source[key]["sha256"] or p.stat().st_size!=source[key]["bytes"]:
                raise ValueError("Recording differs from review inventory: "+key)
            hashes[key]=h
    keys=[k for k in hashes if k.endswith("events.csv")]
    events=pd.concat([pd.read_csv(DATA/k,names=["time","type"],comment="#") for k in keys]).sort_values("time")
    return hashes,events


def direct(events):
    """A withheld spot side carries only within one live interval, with its own publication receipt."""
    chunks=[pd.read_csv(DATA/d/"quotes.csv",names=["recv","src","bid","ask"],comment="#") for d in DATES]
    raw=pd.concat(chunks,ignore_index=True)
    resets=events.time.to_numpy();cursor=0;epoch=0;prev=-1;water=-1
    bid=ask=0;lastb=lasta=sb=sa=-1
    out=np.empty((len(raw),len(Q_COL)),np.int64);regress=[];stat=Counter()
    for i,(t,src,b,a) in enumerate(raw.itertuples(index=False,name=None)):
        reset=False
        while cursor<len(resets) and resets[cursor]<=t:cursor+=1;reset=True
        gap=prev>=0 and t-prev>GAP
        if gap:stat["gaps_gt5s"]+=1
        if prev>=0 and t<prev:regress.append((int(t),int(water)))
        if reset or gap or t<prev:
            epoch+=1;bid=ask=0;lastb=lasta=sb=sa=-1
        if b>0:bid=b;lastb=t;sb=src
        if a>0:ask=a;lasta=t;sa=src
        stat["bid_absent"]+=int(b==0);stat["ask_absent"]+=int(a==0)
        valid=bid>0 and ask>bid and t>=water
        water=max(water,t)
        out[i]=(water,bid,ask,lastb,lasta,sb,sa,epoch,int(valid));prev=t
    z=pd.DataFrame(out,columns=Q_COL).drop_duplicates("recv",keep="last")
    latency=[]
    for day,s in zip(DATES,chunks):
        lag=s.recv-s.src
        latency.append(dict(date=day,records=len(s),partial_bid_absent=int(s.bid.eq(0).sum()),
             partial_ask_absent=int(s.ask.eq(0).sum()),server_missing=int(s.src.le(0).sum()),
             recv_minus_src_ms=np.quantile(lag[s.src.gt(0)],[0,.05,.5,.95,.99,1]).tolist(),
             duplicate_adjacent=int(s.recv.diff().eq(0).sum()),server_regressions=int(s.src.diff().lt(0).sum())))
    return z,regress,dict(stat),latency


def parse_ops(row):
    pieces=row.split();t=int(pieces[0]);new=[];gone=[]
    for op in pieces[1:]:
        if op[:1]==b"-":gone.append(int(op[1:]))
        elif op[:1]==b"+":
            uid,side,px,v=op[1:].split(b":")
            if side not in (b"b",b"a"):raise ValueError("Invalid depth side")
            new.append((int(uid),side==b"b",int(px),int(v)))
        else:raise ValueError("Invalid depth operation")
    return t,new,gone


def visible(book):
    """Youngest live quote at each positive best and the alternate zero-inclusive displayed BBO."""
    b=a=allb=alla=0;bt=at=-1
    for isbid,px,qty,born in book.values():
        if isbid:
            allb=max(allb,px)
            if qty>0:
                if px>b:b=px;bt=born
                elif px==b:bt=max(bt,born)
        else:
            if not alla or px<alla:alla=px
            if qty>0:
                if not a or px<a:a=px;at=born
                elif px==a:at=max(at,born)
    return b,a,bt,at,allb,alla


def depth(events):
    book={};cursor=0;prev=water=last_seed=cut=-1;epoch=0;anchored=False
    ev=list(events.itertuples(index=False,name=None));rows=[];regress=[];stats=Counter();seeds=[]
    for day in DATES:
        with (DATA/day/"depth.csv").open("rb") as stream:
            for line in stream:
                if line.startswith(b"#"):continue
                t,new,gone=parse_ops(line)
                while cursor<len(ev) and ev[cursor][0]<=t:
                    when,kind=ev[cursor];cursor+=1
                    # The stream-ready notification can follow its complete snapshot by one millisecond.
                    if not(kind=="STREAMING" and 0<=when-last_seed<=1):
                        book.clear();anchored=False;epoch+=1
                pos_b=sum(int(b and v>0) for _,b,_,v in new);pos_a=sum(int(not b and v>0) for _,b,_,v in new)
                seed=not gone and pos_b>=5 and pos_a>=5
                gap=prev>=0 and t-prev>GAP
                if gap or t<prev:epoch+=1;cut=t
                if gap:stats["gaps_gt5s"]+=1
                if t<prev:regress.append((int(t),int(water)))
                if seed:
                    book.clear();anchored=True;cut=t;last_seed=t;seeds.append((int(t),pos_b,pos_a));epoch+=1
                if new and gone:stats["overlap_same_packet_ids"]+=len({uid for uid,_,_,_ in new}.intersection(gone))
                for uid in gone:
                    if book.pop(uid,None) is None:stats["orphan_deletions"]+=1
                for uid,b,px,v in new:
                    if v<0 or px<=0:raise ValueError("Negative volume or malformed price")
                    if v==0:stats["zero_volume_new"]+=1
                    book[uid]=(b,px,v,t)
                b,a,bt,at,allb,alla=visible(book)
                inherited=any(since<cut for _,_,_,since in book.values())
                valid=anchored and 0<b<a and not inherited and t>=water
                stats["post_gap_inherited"]+=int(inherited)
                stats["price_diff_with_zero_levels"]+=int(bool(b and a) and (b!=allb or a!=alla))
                stats["empty_or_one_sided_positive"]+=int(not(b and a))
                stats["nonpositive_spread"]+=int(b>0 and a>0 and a<=b)
                water=max(water,t);rows.append((water,b,a,bt,at,allb,alla,epoch,int(valid)));prev=t
    frame=pd.DataFrame.from_records(rows,columns=D_COL).drop_duplicates("recv",keep="last")
    return frame,regress,dict(stats),seeds


def asof(z,grid):
    idx=np.searchsorted(z.recv.to_numpy(),grid,"right")-1
    take=z.iloc[np.maximum(0,idx)].reset_index(drop=True)
    take["valid"]=(idx>=0)&(take.valid.to_numpy()>0)
    return take


def suspend(grid,regress,events):
    clear=np.ones(len(grid),bool)
    for lo,hi in regress:clear&=~((grid>=lo)&(grid<=hi))
    since=None
    for t,kind in events.itertuples(index=False,name=None):
        if kind=="DISCONNECTED":since=t
        elif kind=="STREAMING" and since is not None:
            clear&=~((grid>=since)&(grid<t));since=None
    if since is not None:clear&=grid<since
    return clear


def direct_epoch(q,grid,events):
    starts=events.loc[events.type.eq("STREAMING"),"time"].to_numpy()
    ix=np.searchsorted(starts,grid,"right")-1
    bound=starts[np.maximum(ix,0)]
    return (ix>=0)&(q.qb.to_numpy()>=bound)&(q.qa.to_numpy()>=bound)


def metrics(d,q,m):
    x=(d.bid.to_numpy()-q.bid.to_numpy())[m]/UNIT;y=(d.ask.to_numpy()-q.ask.to_numpy())[m]/UNIT
    if not len(x):return dict(seconds=0)
    mid=(x+y)*.5;mx=np.maximum(abs(x),abs(y))
    return dict(seconds=len(x),exact_bid=float((x==0).mean()),exact_ask=float((y==0).mean()),
                exact_both=float(((x==0)&(y==0)).mean()),within_cent_both=float((mx<=.0100001).mean()),
                within_5c_both=float((mx<=.0500001).mean()),exceeds_10c_any=float((mx>.100001).mean()),
                mean_d_minus_q_bid=x.mean(),mean_d_minus_q_ask=y.mean(),median_signed_mid=np.median(mid),
                mean_abs_mid=np.mean(abs(mid)),median_abs_mid=np.median(abs(mid)),p95_abs_mid=np.quantile(abs(mid),.95),
                p99_abs_mid=np.quantile(abs(mid),.99),median_max_side=np.median(mx),p95_max_side=np.quantile(mx,.95),
                p99_max_side=np.quantile(mx,.99),max_side=np.max(mx))


def publication_age(d,q,grid,offset=0):
    return np.column_stack((grid+offset-q.qb,grid+offset-q.qa,grid-d.db,grid-d.da))


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    hashes,events=loads();q,qreg,qcounts,lat=direct(events);d,dreg,dcounts,seeds=depth(events)
    summary=[];bins=[];lags=[];ages=[]
    for day in DATES:
        start=pd.Timestamp(day,tz="UTC").value//10**6;end=start+86400000
        times=np.arange(start,end,1000,dtype=np.int64)
        qs=q[q.recv.between(start,end-1)];ds=d[d.recv.between(start,end-1)]
        g=times[(times>=max(qs.recv.min(),ds.recv.min()))&(times<=min(qs.recv.max(),ds.recv.max()))]
        fq=asof(q,g);fd=asof(d,g)
        age=publication_age(fd,fq,g)
        direct_valid=suspend(g,qreg+dreg,events)&direct_epoch(fq,g,events)&fq.valid.to_numpy()
        good=direct_valid&fd.valid.to_numpy()&(g-fd.recv.to_numpy()<5000)
        ok5=good&(age.max(1)<5000)
        event1=good&(np.max(age[:,:2],axis=1)<1000)&(g-fd.recv.to_numpy()<1000)
        strict=good&(age.max(1)<1000)
        sync=strict&(np.ptp(age,axis=1)<=100)
        for name,ok in [("positive_5s",ok5),("packet_1s",event1),("four_sides_1s",strict),
                        ("four_sides_250ms",good&(age.max(1)<250)),("four_sides_1s_within_100ms",sync)]:
            summary.append(dict(date=day,cohort=name,overlap_clock_seconds=len(g),**metrics(fd,fq,ok)))
            for i,field in enumerate(["spot_bid","spot_ask","positive_depth_bid","positive_depth_ask"]):
                vals=age[ok,i]
                if len(vals):
                    ages.append(dict(date=day,cohort=name,field=field,q50_ms=np.median(vals),
                        q90_ms=np.quantile(vals,.9),q99_ms=np.quantile(vals,.99)))
        zeros=fd.copy();zeros["bid"]=fd.all_bid;zeros["ask"]=fd.all_ask
        summary.append(dict(date=day,cohort="zero_inclusive_on_same_fresh_clocks",overlap_clock_seconds=len(g),**metrics(zeros,fq,strict)))
        # Measure range solely from previous and current spot quotes of one continuous episode.
        mid=(fq.bid+fq.ask)*.5/UNIT
        window=mid.where(direct_valid & (age[:,:2].max(axis=1)<5000)).rolling(61,min_periods=61)
        span=(window.max()-window.min()).where(fq.epoch.eq(fq.epoch.shift(60)))
        vol=np.digitize(span,[.50,1.50])
        sp=np.digitize((fq.ask-fq.bid).to_numpy(),[15001,25001])
        for v,s in itertools.product(range(3),repeat=2):
            ok=strict&np.isfinite(span)&(v==vol)&(s==sp)
            bins.append(dict(date=day,spread_bin=s,range_bin=v,**metrics(fd,fq,ok)))
        # Compare shifted spot only for diagnostics, using identical timestamps across all offsets.
        shifted={l:asof(q,g+l) for l in LAGS}
        common=strict.copy()
        for lag,tick in shifted.items():
            qage=np.maximum(g+lag-tick.qb.to_numpy(),g+lag-tick.qa.to_numpy())
            same_epoch=tick.epoch.to_numpy()==fq.epoch.to_numpy()
            common&=suspend(g+lag,qreg+dreg,events)&direct_epoch(tick,g+lag,events)&tick.valid.to_numpy()&(qage<1000)&same_epoch&(g+lag>=start)&(g+lag<end)
        for lag,tick in shifted.items():
            adjacent=common[1:]&common[:-1]&(np.diff(fd.epoch)==0)&(np.diff(tick.epoch)==0)
            depth_change=np.diff(fd.bid+fd.ask)[adjacent];spot_change=np.diff(tick.bid+tick.ask)[adjacent]
            corr=np.corrcoef(depth_change,spot_change)[0,1] if len(depth_change)>1 else np.nan
            lags.append(dict(date=day,spot_offset_ms=lag,matched_increments=int(adjacent.sum()),
                             mid_change_correlation=corr,**metrics(fd,tick,common)))
    groups=pd.DataFrame(bins);names=["exact_both","within_cent_both","mean_abs_mid","p95_max_side"]
    common=groups.groupby(["spread_bin","range_bin"]).seconds.min().rename("common_weight")
    groups=groups.join(common,on=["spread_bin","range_bin"])
    normalized=[]
    for day,h in groups.groupby("date"):
        z=h[h.common_weight>0]
        normalized.append(dict(date=day,common_cell_seconds=int(z.common_weight.sum()),cells=len(z),
                 **{k:np.average(z[k],weights=z.common_weight) for k in names[:3]}))
    tables={"source_comparison.csv":pd.DataFrame(summary),"matched_spread_volatility.csv":groups,
            "matched_dates.csv":pd.DataFrame(normalized),"lag_diagnostics.csv":pd.DataFrame(lags),"side_age.csv":pd.DataFrame(ages)}
    for name,tab in tables.items():tab.to_csv(out/name,index=False)
    write_json(out/"complete.json",dict(status="COMPLETE",source=sha256(Path(__file__)),inputs=hashes,
           inventory=sha256(INVENTORY),code_copies={p:sha256(VITIA/"vitia-lean/lean"/p) for p in ("ctrader.py","market.py","book.py","recorder.py")},
           quote_stats=qcounts,depth_stats=dcounts,quote_source_delays=lat,seed_snapshots=seeds,
           stream_events=events.to_dict("records"),direct_regressions=qreg,depth_regressions=dreg,
           lag_meaning="spot(t+delta) compared to depth(t); positive shift is retrospective only",
           ranges=["range<0.50","0.50<=range<1.50","range>=1.50"],spreads=["spread<=0.15","0.15<spread<=0.25","spread>0.25"],
           output={k:sha256(out/k) for k in tables}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,default=OUT);run(p.parse_args().out)
