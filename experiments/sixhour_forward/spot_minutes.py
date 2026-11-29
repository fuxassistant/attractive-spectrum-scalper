"""Independent XAUUSD M1 physical backcast with explicit intrabar uncertainty."""
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from experiments.brick_risk_player.levels import schedule
from experiments.landmark_level_routes.calendar import market_clocks
from experiments.landmark_regimes.calendar import REGULAR_NAMES
from .evaluate import forecast
from .source import OUT,ROOT

MIN=60_000_000_000
SCALE=1000
DEST=OUT/"spot/m1"
CSV=ROOT/"data/raw/ctrader/OHLC/xauusd_m1_full.csv"
META=Path("D:/Depth/m5/data/xauusd_m1_full.csv.metadata.json")


@njit
def first_close_signal(t,v,origin,deadline,level,band=500):
    """Return known-at-close four-out/two-back with strict minute support up to decision."""
    start=np.searchsorted(t,origin)
    end=np.searchsorted(t,deadline)
    if start==0 or t[start-1]!=origin-1:
        return (-1,-1,-1,-1,-1,False)
    approach=1 if level>v[start-1,3] else -1
    touch=depart=sign=-1
    peak=0
    clean=True
    for i in range(start,end):
        if t[i]!=t[i-1]+1:
            break
        z=v[i,3]-level
        if touch<0:
            if abs(z)<=band:
                touch=i
            elif z*approach>band:
                break
        elif depart<0:
            if abs(z)>=4*band:
                depart=i
                sign=1 if z>0 else -1
                peak=abs(z)
        else:
            outward=sign*z
            if outward<=band:
                break
            if v[i,2]<=level+band and v[i,1]>=level-band:
                clean=False
            peak=max(peak,outward)
            if peak>=8*band and peak-outward>=4*band and t[i]+1<deadline:
                return (touch,depart,i,sign,peak,clean)
    return (-1,-1,-1,-1,-1,False)


@njit
def future_bounds(t,v,signal,deadline,level,band=500):
    # First observed O,H,L,C in zone is evidence of an actual published price in the zone.
    # A straddling H/L alone can jump across the entire band. Missing minutes widen only the upper bound.
    end=np.searchsorted(t,deadline)
    exact=possible=False
    exact_i=-1
    gaps=end-signal-1 != deadline-t[signal]-1
    for j in range(signal+1,end):
        possible=possible or (v[j,2]<=level+band and v[j,1]>=level-band)
        for col in range(4):
            if abs(v[j,col]-level)<=band:
                exact=True
                if exact_i<0:exact_i=j
    return exact,possible or gaps,possible,gaps,exact_i


def clocks(day):
    if day>="2025-10-01":
        pairs=market_clocks(day)
    else:
        pairs=[(t,"+".join(n for n in name.split("+") if n in REGULAR_NAMES))
               for t,name in schedule(day)]
    close=pd.Timestamp(day+" 16:00",tz="America/New_York").value//MIN
    return [(int(stamp//MIN),name) for stamp,name in pairs if name and stamp//MIN<close]+[(int(close),"NY16")]


def anchors(day,t,v,marks):
    slots=clocks(day)
    for clock,name in slots[:-1]:
        for bank,start in (("clock",clock),("shift",clock-20)):
            lo=t.searchsorted(start); hi=t.searchsorted(start+5)
            if hi-lo!=5 or t[lo]!=start or t[hi-1]!=start+4:
                continue
            window=v[lo:hi]
            def bin500(z):return int((z+250)//500)
            closes=[bin500(z) for z in window[:,3]]
            values,counts=np.unique(closes,return_counts=True)
            for kind,zone in (("low",bin500(window[:,2].min())),("high",bin500(window[:,1].max())),
                              ("dwell",values[counts.argmax()])):
                marks.append((clock+5,bank,int(zone),kind))
    return slots


def nearest(all_marks,origin,price):
    # Frozen geometry: first eligible cell at 2..12 USD per side, last-published source defines kind.
    for bank in ("clock","shift"):
        latest={}
        for published,source,cell,kind in all_marks:
            if published>origin or source!=bank:
                continue
            if cell not in latest or latest[cell][0]<published:
                latest[cell]=(published,{kind})
            elif latest[cell][0]==published:
                latest[cell][1].add(kind)
        for direction in (-1,1):
            valid=[cell for cell in latest if 2000<=direction*(cell*500-price)<=12000]
            if valid:
                cell=min(valid,key=lambda z:direction*(z*500-price))
                kinds=latest[cell][1]
                yield bank,cell*500,next(iter(kinds)) if len(kinds)==1 else "mixed"
    # Uniform $5 levels at the same decision times are a mechanical geometry control.
    for direction in (-1,1):
        cells=np.arange((price-12000)//5000,(price+12000)//5000+1)*5000
        valid=[c for c in cells if 2000<=direction*(c-price)<=12000]
        if valid:
            yield "grid5",int(min(valid,key=lambda c:direction*(c-price))),"grid"


def run():
    DEST.mkdir(parents=True,exist_ok=True)
    metadata=json.loads(META.read_text(encoding="utf-8-sig"))
    with CSV.open("rb") as stream:digest=hashlib.file_digest(stream,"sha256").hexdigest()
    assert digest==metadata["csv_sha256"]
    bars=pd.read_csv(CSV,usecols=["timestamp_ms","open","high","low","close"])
    assert len(bars)==metadata["bar_count"] and bars.notna().all().all()
    t,b=bars.timestamp_ms.to_numpy(),bars[["open","high","low","close"]].to_numpy()
    assert np.all(t%60000==0) and np.all(np.diff(t)>0)
    v=np.rint(b*SCALE).astype(np.int64)
    assert np.max(np.abs(v/SCALE-b))<1e-7
    assert np.all((v[:,1]>=v[:,[0,2,3]].max(axis=1)) & (v[:,2]<=v[:,[0,1,3]].min(axis=1)))
    t=t//60000
    del b,bars
    pool=deque()
    rows=[]; slots=[]
    for date in pd.bdate_range("2012-12-17","2026-09-10"):
        day=str(date.date()); monday=date-pd.Timedelta(days=date.weekday()+7)
        while pool and pool[0][0]<monday:pool.popleft()
        today=[]
        clock_list=anchors(day,t,v,today)
        pool.append((date,today))
        if day<"2013-01-01":continue
        full_map=[r for _,dates in pool for r in dates]
        london=pd.Timestamp(day+" 08:00",tz="Europe/London").value//MIN
        for (start,name),(deadline,next_name) in zip(clock_list,clock_list[1:]):
            origin=start+5
            if origin<london or origin>=deadline:continue
            i=t.searchsorted(origin)-1
            avail=t[i]==origin-1
            slots.append(dict(day=day,clock=name,origin=origin,origin_known=avail))
            if not avail:continue
            for bank,level,kind in nearest(full_map,origin,v[i,3]):
                touch,depart,signal,sign,peak,clean=first_close_signal(t,v,origin,deadline,level)
                if signal<0:continue
                exact,upper,possible,gap,exact_i=future_bounds(t,v,signal,deadline,level)
                remain=sign*(v[signal,3]-level)/SCALE-.5
                stamp=t[signal]+1
                rows.append(dict(day=day,id=f"{day}_{origin}_{bank}_{level}",clock=name,next_clock=next_name,bank=bank,
                                 center=level/SCALE,kind=kind,origin=int(origin),out=-sign,signal=stamp,side=-sign,
                                 touch=t[touch]+1,depart=t[depart]+1,peak=peak/SCALE,remain=remain,minutes=deadline-stamp,
                                 clean=clean,lower=exact,upper=upper,range_overlap=possible,gap=gap,
                                 exact_known_minute=t[exact_i]+1 if exact_i>=0 else -1))
        if date.month==12 and date.day==15:print(day,len(rows),flush=True)
    x=pd.DataFrame(rows)
    assert x.id.is_unique and (x.lower<=x.upper).all() and (x.minutes>0).all()
    scores,th,_=forecast(x)
    for label,limit in th["geometry"].items():scores[label]=scores.geometry>=limit
    scores["all"]=True
    intervals=np.select([scores.day<"2025-01-01",scores.day<"2025-10-01"],["2013_2024","2025JanSep"],default="GC_calendar")
    scores["period"]=intervals;scores.to_parquet(DEST/"signals.parquet",index=False,compression="zstd")
    coverage=pd.DataFrame(slots);coverage.to_parquet(DEST/"coverage.parquet",index=False,compression="zstd")
    summaries=[];weeks=[]
    for (period,bank),g in scores.groupby(["period","bank"]):
        days=coverage[coverage.origin_known].day.drop_duplicates()
        if period=="2013_2024":days=days[days<"2025-01-01"]
        elif period=="2025JanSep":days=days[days.between("2025-01-01","2025-09-30")]
        else:days=days[days>="2025-10-01"]
        for plan in ("all","wide","strict"):
            for kind,h in [("any",g),("extrema",g[g.kind.isin(["high","low"])]),("clean",g[g.clean])]:
                f=h[h[plan]]
                daily=f.groupby("day").agg(candidates=("id","size"),lo=("lower","sum"),hi=("upper","sum")).reindex(days,fill_value=0)
                date=pd.to_datetime(daily.index)
                w=daily.groupby((date-pd.to_timedelta(date.weekday,unit="D")).strftime("%Y-%m-%d")).sum()
                rate=w.lo.div(w.candidates.replace(0,np.nan))
                summaries.append(dict(period=period,bank=bank,plan=plan,subset=kind,supported_days=len(daily),
                                      n=len(f),n_days=f.day.nunique(),lower=f.lower.mean(),upper=f.upper.mean(),gap=f.gap.mean(),
                                      weekly_rate_median=rate.median(),weekly_rate_q10=rate.quantile(.1),days_two=daily.candidates.ge(2).sum(),
                                      lower_n=f.lower.sum(),upper_n=f.upper.sum(),observed_weeks=len(w),weeks_with_signal=rate.count()))
                w.index.name="week"
                weeks.append(w.reset_index().assign(period=period,bank=bank,plan=plan,subset=kind))
    pd.DataFrame(summaries).to_csv(DEST/"summary.csv",index=False)
    pd.concat(weeks).to_csv(DEST/"weeks.csv",index=False)
    fields=["source","first_bar_utc","last_bar_utc","bar_count","csv_sha256"]
    (DEST/"source.json").write_text(json.dumps({k:metadata[k] for k in fields},indent=2))


if __name__=="__main__":
    run()
