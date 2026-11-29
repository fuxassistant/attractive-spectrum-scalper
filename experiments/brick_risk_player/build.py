import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from experiments.small_take_player.inputs import OUT as PARENT, RESULTS, book, folder
from experiments.small_take_player.context import main_hours
from .levels import LevelMemory, local_features, schedule
from .paths import ARMS, LAT, NS, SCALES, brick_clock, excursions, profiles, trail

OUT = RESULTS/"brick_risk_player"
KEY = ["day","bank","id","relative"]
HORIZONS = ["90m","clock","60s","5m"]+[f"r{sc}_{n}" for sc in SCALES for n in (10,20)]


def tape(day):
    q = book(day)
    t,bb,aa,ep = (q[c].to_numpy() for c in ("available_ns","bid_nano","ask_nano","epoch"))
    good = q.valid.to_numpy() & (bb>0) & (aa>bb) & (q.bid_size.to_numpy()>0) & (q.ask_size.to_numpy()>0)
    reset = np.r_[True,(np.diff(t)>15*NS)|(np.diff(ep)!=0)|(good[1:]!=good[:-1])]
    seg = np.where(good, reset.cumsum(), -1).astype("int32")
    # Keep the last quote before each reset as well as a heartbeat. Transaction age
    # and session end are always checked against the uncompressed publication clock.
    take = reset | np.r_[reset[1:],True] | np.r_[True,(np.diff(bb)!=0)|(np.diff(aa)!=0)
                                                |(np.diff(t//NS)!=0)]
    assert ((bb[good]%LAT==0)&(aa[good]%LAT==0)).all()
    return t, t[take], (bb[take]//LAT).astype("int32"), (aa[take]//LAT).astype("int32"), seg[take]


def frames(day):
    rows = []
    for bank,base in (("trend",PARENT),("range",PARENT/"range")):
        path=base/"days"/(day+"_entries.parquet")
        if path.exists():
            frame=pd.read_parquet(path)
            if len(frame):
                rows.append(frame.assign(bank=bank))
    return pd.concat(rows,ignore_index=True)


def asof(raw,t,seg,at):
    i=t.searchsorted(at,"right")-1
    j=raw.searchsorted(at,"right")-1
    if min(i,j)<0 or at>raw[-1] or at-raw[j]>15*NS or seg[i]<0:
        return -1
    return int(i)


def calendar(day,raw,t,b,a,seg,memory):
    refs, rows = [], []
    mid=(b+a)/20
    for stamp,name in schedule(day):
        i=asof(raw,t,seg,stamp)
        price=mid[i] if i>=0 else np.nan
        refs.append((stamp,name,price))
        for offset in (-900,0):
            origin=stamp+offset*NS
            first,last=[asof(raw,t,seg,h) for h in (origin,origin+300*NS)]
            valid=min(first,last)>=0 and seg[first]==seg[last]
            zone=mid[first] if first>=0 else np.nan
            vals=memory.at(zone,origin+300*NS,origin,1) if valid else [np.nan]*6
            path=mid[first:last+1] if valid else np.empty(0)
            rows.append(dict(day=day,landmark=name,time=stamp,offset_s=offset,
                             valid=valid,anchor_px=zone,range5=np.ptp(path) if valid else np.nan,
                             end_displacement=(path[-1]-path[0]) if valid else np.nan,
                             dwell=vals[0],log_rate=vals[1],wide=vals[2],visits=vals[3]))
    return refs,rows


def build(day):
    dest=OUT/"days"/day
    dest.mkdir(parents=True,exist_ok=True)
    rows=frames(day)
    raw,t,b,a,seg=tape(day)
    mid=(b+a)/20
    cuts=np.r_[0,np.flatnonzero(np.diff(seg))+1,len(t)]
    memory=LevelMemory(t,b,a,seg)
    anchors,cal=calendar(day,raw,t,b,a,seg,memory)
    schedule_t=np.array([r[0] for r in anchors])
    zones=pd.read_parquet(folder(day)/"zones.parquet",filters=[("origin","==",0),("sc",">=",100)]).sort_values("t")
    z=zones.t.to_numpy(),zones.center.to_numpy(),("RE"+zones.sc.astype(str)).to_numpy()
    bricks=pd.read_parquet(folder(day)/"bricks.parquet")
    br={}
    for sc in SCALES:
        g=bricks[bricks.sc==sc].sort_values("t")
        br[sc]=(g.t.to_numpy(),g.di.to_numpy(dtype=np.int64),g.batch.to_numpy(dtype=np.int64),g.batch.cumsum().to_numpy())
        assert (np.diff(br[sc][0])>0).all()
    bell=main_hours(day)[1]
    features,oracles,paths=[],[],[]
    for row in rows.itertuples(index=False):
        key={k:getattr(row,k) for k in KEY}
        signal,entry,side=int(row.signal_ns),int(row.entry_ns),int(row.side)
        si=asof(raw,t,seg,signal)
        at=asof(raw,t,seg,entry)
        nxt=schedule_t.searchsorted(entry,"right")
        when,label=anchors[nxt][:2] if nxt<len(anchors) else (bell,"session_end")
        x=dict(key,mid=np.nan,context_ok=False,next_clock=label,next_minutes=(when-signal)/NS/60)
        if si>=0:
            begin=cuts[cuts.searchsorted(si,"right")-1]
            prev=asof(raw,t,seg,signal-30*NS)
            seen=prev>=begin and prev>=0
            vals=mid[prev:si+1] if seen else np.array([np.nan])
            x.update(mid=mid[si],context_ok=True,**local_features(
                row,mid[si],mid[prev] if seen else np.nan,vals.min(),vals.max(),signal,
                z,anchors,memory,t[begin]))
        features.append(x)
        deadline=min(entry+5400*NS,bell-LAT)
        can_enter=min(si,at)>=0 and seg[si]==seg[at] and deadline>=entry
        if can_enter:
            stop=cuts[cuts.searchsorted(at,"right")]-1
            obs_end=int(t[stop])
            elapsed_cap=min(deadline,obs_end)
            limits=[deadline,min(deadline,when),min(deadline,entry+60*NS),min(deadline,entry+300*NS)]
            requested_counts=[0]*4
            actual_counts=[0]*4
            for sc in SCALES:
                time,_,_,counts=br[sc]
                for n in (10,20):
                    h,c=brick_clock(time,counts,entry,elapsed_cap,n)
                    limits.append(h if c>=n else deadline)
                    requested_counts.append(n); actual_counts.append(c)
            ends=t.searchsorted(np.minimum(limits,obs_end),"right")-1
            liq=b if side==1 else a
            paid=int(a[at] if side==1 else b[at])
            prof=profiles(t,liq,at,ends,paid,side)
        for k,name in enumerate(HORIZONS):
            y=dict(key,horizon=name,status="entry_missing")
            if can_enter:
                requested,actual=requested_counts[k],actual_counts[k]
                end=int(max(entry,min(limits[k],obs_end)))
                status=("support_gap" if limits[k]>obs_end else "brick_censored" if actual<requested
                        else "session_cap" if name=="90m" and deadline<entry+5400*NS
                        else "time_cap" if name=="clock" and when>deadline
                        else "session_cap" if name in ("60s","5m") and deadline<entry+(60 if name=="60s" else 300)*NS
                        else "complete")
                v=prof[k]
                y.update(status=status,seconds=(end-entry)/NS,end_ns=end,bodies=actual,mfe=v[0]/10,
                         mae=v[1]/10,peak_dd=v[2]/10,last=v[3]/10,stop4_ns=v[16])
                for m,target in enumerate((1,4,8)):
                    j=4+m*4
                    hit=v[j]>=0
                    y.update({f"hit{target}_ns":v[j],f"pre{target}_risk":v[j+1]/10 if hit else np.nan,
                              f"pre{target}_dd":v[j+2]/10 if hit else np.nan})
            oracles.append(y)
        for risk,name in zip((20,40,80,40),ARMS):
            p=dict(key,arm=name,reason="unknown",end_ns=-1,cash=np.nan)
            if can_enter:
                last=t.searchsorted(elapsed_cap,"right")-1
                trigger,why=trail(t,liq,at,last,paid,deadline,side,risk,name=="renko4",*br[100][:3])
                trigger=max(entry,trigger)
                due=trigger+LAT
                e=asof(raw,t,seg,due)
                if e>=at and e<=stop and (why!=4 or deadline<=obs_end):
                    lo,hi,dd=excursions(liq,at,e,paid,side)
                    p.update(reason=("","stop","protected","renko","timer")[why],end_ns=due,
                             trigger_ns=trigger,cash=side*(liq[e]-paid)/10,low=lo,high=hi,dd=dd,
                             price_in=paid/10,price_out=liq[e]/10,fill_age_ms=(due-raw[raw.searchsorted(due,"right")-1])/1e6)
            paths.append(p)
    # Construct nanosecond columns directly from integer dictionaries. A pandas
    # float intermediate would round timestamps on days with unsupported offers.
    for name,records in (("x",features),("oracle",oracles),("arms",paths),("clock",cal)):
        frame=pd.DataFrame(records)
        for col in frame:
            if col.endswith(("_ns","_pub")):
                frame[col]=np.fromiter((r.get(col,-1) for r in records),np.int64)
        frame.to_parquet(dest/(name+".parquet"),index=False,compression="zstd")
    return day,len(rows)


def dates():
    return sorted(p.name[:10] for p in (PARENT/"days").glob("*_entries.parquet"))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--dates",nargs="+")
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    days=args.dates or dates()
    if args.resume:
        days=[d for d in days if not (OUT/"days"/d/"clock.parquet").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,result in enumerate(pool.map(build,days)):
            if i%10==0 or i==len(days)-1:
                print(i+1,*result,flush=True)
