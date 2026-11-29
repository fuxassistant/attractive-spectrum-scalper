"""Test a crossing of the previous observed UTC day's price range without any learned entry signal."""
import json
import numpy as np
import pandas as pd
from numba import njit

from .legacy import RESULT,SCRATCH
from .legacy_gc import DEST,upstream
from .weekly import scores


SAVE=RESULT/"previous_day_edges"
ERAS=(("2013_18","2013-01-01","2018-12-31"),("2019_21","2019-01-01","2021-12-31"),
      ("2022_24","2022-01-01","2024-12-31"),("2025_26","2025-01-01","2026-09-10"),
      ("native_cal","2026-04-01","2026-05-31"),("native_test","2026-06-01","2026-09-01"),
      ("native_sep","2026-09-02","2026-09-10"))


def source():
    data=upstream()
    pieces=[]
    for p in sorted((SCRATCH/"market_repr_v1/lines").glob("*.parquet")):
        g=pd.read_parquet(p,columns=["timestamp_ms","high","low","close"])
        g["utc"]=g.timestamp_ms//86400000
        pieces.append(g.groupby("utc").agg(hi=("high","max"),lo=("low","min"),last=("close","last"),n=("close","size")))
    raw=pd.concat(pieces).groupby(level=0).agg({"hi":"max","lo":"min","last":"last","n":"sum"}).sort_index()
    raw["published_ms"]=(raw.index.to_numpy()+1)*86400000
    prev=raw.shift(1)
    utc=(np.asarray(data.time)-60000)//86400000
    days=prev.reindex(utc)
    # A UTC date ends before any state belonging to the next observed date.
    ok=days.published_ms.notna().to_numpy()
    assert (days.published_ms.to_numpy()[ok]<=data.time[ok]).all()
    h,l,last=(days[x].to_numpy() for x in ("hi","lo","last"))
    names=data.manifest["feature_names"]
    audit={}
    for col,edge in (("day_last_high_distance_atr",h),("day_last_low_distance_atr",l)):
        field=data.X[:,names.index(col)]
        derived=np.divide(edge-data.close,data.atr,out=np.full(len(edge),np.nan),where=data.atr>1e-8)
        same=np.isclose(derived,field,rtol=1e-5,atol=5e-5,equal_nan=True)
        audit[col]=dict(finite=int(np.isfinite(derived).sum()),violations=int((~same).sum()))
        assert same.all(),audit
    (SAVE/"level_lineage.json").write_text(json.dumps(dict(rows=len(utc),days=len(raw),checks=audit,
        previous_date="immediately prior observed UTC date, raw M1 high and low",full_session_assumed=False),indent=2))
    f=pd.DataFrame(dict(available_ms=data.time,utc=utc,hi=h,lo=l,last=last,close=data.close,
                      phase=data.phase,eligible=data.eligible,atr=data.atr,
                      slope=data.X[:,names.index("line_30_slope3_atr")],live=True,
                      ask=data.fill+.225,bid=data.fill-.225,fill_ok=data.fill_contiguous))
    # .225 is the adverse cost of one fill. Use half-spread .225 on each side.
    return f,raw


@njit
def observe(t,day,cl,hi,lo,slope,phase,eligible,live,valid,confirm,first_only,trend_filter):
    records=np.empty((len(t)//2+1,5),np.int64)
    n=0
    sign=0
    pending=0
    touches=np.zeros(2,np.int64)
    entry=-1
    seen=0
    previous_phase=0
    for i in range(len(t)):
        new=i==0 or day[i]!=day[i-1]
        if new:
            if sign:
                records[n]=np.array([entry,-1,sign,seen,0])
                n+=1
            sign=0
            pending=0
            touches[:]=0
        if not live[i]:
            pending=0
            continue
        side=1 if cl[i]>hi[i] else (-1 if cl[i]<lo[i] else 0)
        if sign:
            if side!=sign or phase[i]!=previous_phase:
                records[n]=np.array([entry,i if valid[i] else -1,sign,seen,1])
                n+=1
                sign=0
            continue
        if new or not eligible[i] or not np.isfinite(hi[i]+lo[i]) or not live[i-1] or t[i]-t[i-1]!=180000:
            pending=0
            continue
        prior=1 if cl[i-1]>hi[i] else (-1 if cl[i-1]<lo[i] else 0)
        if side and prior!=side:
            touches[int(side>0)]+=1
            pending=side
            if confirm:
                continue
        elif not (confirm and pending==side and side!=0):
            pending=0
            continue
        pending=0
        rank=touches[int(side>0)]
        if (first_only and rank!=1) or (trend_filter and not side*slope[i]>0):
            continue
        if valid[i]:
            sign=side
            entry=i
            seen=rank
            previous_phase=phase[i]
    if sign:
        records[n]=np.array([entry,-1,sign,seen,0])
        n+=1
    return records[:n]


def run():
    SAVE.mkdir(exist_ok=True)
    f,raw=source()
    native=pd.read_parquet(DEST/"schedule.parquet")
    paired=native.merge(f.drop(columns=["live","ask","bid","fill_ok"]),on="available_ms",validate="one_to_one")
    paired["ask"]=paired.fill_ask
    paired["bid"]=paired.fill_bid
    paired["live"]=paired.dec_seg>=0
    paired["fill_ok"]=paired.live & (paired.dec_seg==paired.fill_seg)
    # Keep all M3 bars for the all-minute instrument. Native entry/exit decisions are possible only on its joined clocks.
    ledgers=[]
    summary=[]
    reference=pd.DatetimeIndex(pd.to_datetime(np.unique(f.loc[f.phase>0,"utc"]),unit="D"))
    for venue,d in (("spot_045",f),("GC",paired)):
        t,day,cl,hi,lo,last,ask,bid=(d[x].to_numpy() for x in
                                ("available_ms","utc","close","hi","lo","last","ask","bid"))
        features=tuple(d[x].to_numpy() for x in ("slope","phase","eligible","live","fill_ok"))
        width=hi-lo
        tracked=pd.DatetimeIndex(pd.to_datetime(np.unique(d.loc[d.phase>0,"utc"]),unit="D"))
        for label,h,l in (("previous_range",hi,lo),("shift_up",hi+.25*width,lo+.25*width),
                          ("shift_down",hi-.25*width,lo-.25*width),("close_center",last+.5*width,last-.5*width)):
            for setup,confirm,first,trend in (("cross",False,False,False),("first",False,True,False),
                          ("second_close",True,False,False),("sma_aligned",False,False,True)):
                cases=observe(t,day,cl,h,l,*features,confirm,first,trend)
                ix,j,side=cases[:,:3].T
                valid=j>=0
                safe=np.maximum(j,0)
                follow=np.where(side>0,bid[safe]-ask[ix],bid[ix]-ask[safe])
                fade=np.where(side>0,bid[ix]-ask[safe],bid[safe]-ask[ix])
                follow[~valid]=np.nan
                fade[~valid]=np.nan
                z=pd.DataFrame(dict(day=pd.to_datetime(day[ix],unit="D"),venue=venue,level=label,setup=setup,
                    signal=t[ix],exit=np.where(valid,t[safe],-1),side=side,test_number=cases[:,3],
                    follow=follow,fade=fade,prior_range=width[ix],atr=d.atr.to_numpy()[ix]))
                ledgers.append(z)
                for name,start,stop in ERAS:
                    if venue=="GC" and name in ("2013_18","2019_21","2022_24"):
                        continue
                    days=tracked[(tracked>=start)&(tracked<=stop)]
                    segment=z[z.day.between(start,stop)]
                    if not len(days):
                        continue
                    for policy in ("follow","fade"):
                        by_day=segment.groupby("day")[policy]
                        net=by_day.sum().where(by_day.count()==by_day.size()).reindex(days,fill_value=0.)
                        opens=by_day.size().reindex(days,fill_value=0)
                        expected=reference[(reference>=max(days.min(),pd.Timestamp(start)))&
                                           (reference<=min(days.max(),pd.Timestamp(stop)))]
                        summary.append(dict(venue=venue,level=label,setup=setup,side_policy=policy,era=name,
                                            expected_source_dates=len(expected),**scores(net,opens)))
    pd.concat(ledgers,ignore_index=True).to_parquet(SAVE/"episodes.parquet",index=False)
    pd.DataFrame(summary).to_csv(SAVE/"scores.csv",index=False)
    print("completed range and matched-width controls",len(summary),flush=True)


if __name__=="__main__":
    run()
