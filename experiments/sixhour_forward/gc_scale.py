"""GC-native volatility-conditioned level grid, simultaneous nominal replay and parity."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from experiments.adaptive_poi_route.build import catalog
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.calendar import market_clocks
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from experiments.landmark_regimes.native import observe
from .source import OUT

DEST=OUT/"scaled_gc";MIN=60*NS


def histograms(day,book,symbol):
    raw,t,b,a,seg=book
    midnight=pd.Timestamp(day,tz="UTC").value
    result=[]
    for stamp,name in market_clocks(day):
        for bank,start in (("clock",stamp),("shift",stamp-20*MIN)):
            if start<midnight:continue
            end=start+5*MIN
            support=observe(book,start,end,start==midnight)
            if not support["supported"]:continue
            i=t.searchsorted(start,"left")-1;j=t.searchsorted(end,"left")
            if support["reset_start"]:
                i=max(0,i+1)+np.flatnonzero(seg[max(0,i+1):j]>=0)[0]
            mid=b[i:j]+a[i:j]
            duration=np.diff(np.r_[np.maximum(t[i:j],start),end])
            price,idx=np.unique(mid,return_inverse=True)
            dwell=np.bincount(idx,weights=duration)
            assert np.isclose(dwell.sum(),end-max(t[i],start),rtol=0,atol=1)
            for px,ns in zip(price,dwell):
                result.append((day,symbol,bank,stamp+5*MIN,int(px),int(ns)))
    return pd.DataFrame(result,columns=["day","symbol","bank","published","mid20","duration"])


def vol_band(book,mid,now):
    raw,t,b,a,seg=book
    previous=index_at(raw,t,seg,now-60*MIN-1)
    current=index_at(raw,t,seg,now-1)
    if previous<0 or current<0 or seg[previous]!=seg[current]:return 0
    ranges=[]
    boundaries=now-MIN*np.arange(60,-1,-1,dtype=np.int64)
    ix=t.searchsorted(boundaries,"left")-1
    for i,j in zip(ix,ix[1:]):
        ranges.append(np.ptp(mid[i:j+1]))
    return max(1,int(np.rint(np.median(ranges)/2)))


def candidates(history,symbol,stamp,price,band):
    for bank in ("clock","shift"):
        piles={}
        for published,_,px,ns in history[bank]:
            if published>stamp:continue
            cells=(2*px+band)//(2*band)
            counts=np.bincount(cells-cells[0],weights=ns)
            mode=cells[0]+counts.argmax()
            for k,cell in (("low",cells[0]),("high",cells[-1]),("dwell",mode)):
                if cell not in piles or published>piles[cell][0]:piles[cell]=(published,{k})
                elif published==piles[cell][0]:piles[cell][1].add(k)
        for side in (-1,1):
            choices=[cell for cell in piles if 4*band<=side*(cell*band-price)<=24*band]
            if not choices:continue
            picked=min(choices,key=lambda cell:side*(cell*band-price))
            kinds=piles[picked][1]
            yield bank,side,picked*band,next(iter(kinds)) if len(kinds)==1 else "mixed"


@njit
def trigger(t,mid,seg,i,end,origin,level,band,approach):
    touch=departure=sign=-1
    peak=-1
    for j in range(i,end):
        if seg[j]!=seg[i]:break
        distance=mid[j]-level
        if touch<0:
            if abs(distance)<=band:touch=j
            elif distance*approach>band:break
        elif departure<0:
            if abs(distance)>=4*band:
                departure=j;sign=1 if distance>0 else -1
                peak=abs(distance)
        else:
            z=sign*distance
            if z<=band:break
            peak=max(peak,z)
            if peak>=8*band and peak-z>=4*band:return j,sign,peak
    return -1,0,0


@njit
def contact(data,mid,i,end,stamp,deadline,side,level,band,cap):
    raw,t,b,a,seg=data
    j=index_at(raw,t,seg,stamp+LAT)
    if j<0 or seg[j]!=seg[i]:return np.nan,-1,-1,np.nan
    paid=(a[j] if side>0 else b[j])/10.
    finish=deadline;status=0;worst=0.
    for k in range(i,end):
        if seg[k]!=seg[i]:return np.nan,-1,-1,np.nan
        gain=side*((b[k] if side>0 else a[k])/10.-paid)
        if k>=j:
            worst=min(worst,gain)
            if gain<=-cap+1e-8:
                finish=max(t[k],stamp+LAT);status=2;break
        if abs(mid[k]-level)<=band:
            finish=max(t[k],stamp+LAT);status=1;break
    exit_ns=finish+LAT
    ex=index_at(raw,t,seg,exit_ns)
    if ex<j or seg[ex]!=seg[j]:return np.nan,-1,-1,np.nan
    pnl=side*((b[ex] if side>0 else a[ex])/10.-paid)
    return pnl,exit_ns,status,-min(worst,pnl)


@njit
def return_outcome(data,mid,i,end,side,level,band,deadline):
    raw,t,b,a,seg=data
    for j in range(i,end):
        if seg[j]!=seg[i]:return -1,-1
        d=(mid[j]-level)*(-side)
        if abs(d)<=band:return 1,t[j]
        if d< -band:return -1,-1
    j=index_at(raw,t,seg,deadline-1)
    return (0,deadline) if j>=0 and seg[j]==seg[i] else (-1,-1)


def day_run(day,source,previous,book):
    raw,t,b,a,seg=book;mid=b+a
    mon=pd.Timestamp(day)-pd.Timedelta(days=pd.Timestamp(day).weekday()+7)
    valid=previous[(previous.day>=str(mon.date()))&(previous.day<=day)&(previous.symbol==source["symbol"])]
    bybank={}
    for bank in ("clock","shift"):
        bybank[bank]=[(stamp,g.symbol.iat[0],g.mid20.to_numpy(),g.duration.to_numpy())
                      for stamp,g in valid[valid.bank==bank].groupby("published",sort=True)]
    close=pd.Timestamp(day+" 16:00",tz="America/New_York").value
    clocks=[(n,k) for n,k in market_clocks(day) if n<close]+[(close,"NY16")]
    rows=[];orders=[];slots=[]
    for (start,name),(deadline,_) in zip(clocks,clocks[1:]):
        stamp=start+5*MIN
        if stamp<int(source["selection_available_ns"]) or stamp>=deadline:continue
        i=index_at(raw,t,seg,stamp)
        band=vol_band(book,mid,stamp) if i>=0 else 0
        slots.append(dict(day=day,clock=name,origin=stamp,admitted=i>=0,vol_unit=band/10.))
        if i<0:continue
        end=t.searchsorted(deadline,"left")
        scales=[("dollars",10)]+([("prior_median_range",band)] if band>0 else [])
        for scale,step in scales:
            for bank,sense,level,kind in candidates(bybank,source["symbol"],stamp,mid[i],step):
                j,depart,peak=trigger(t,mid,seg,i,end,stamp,level,step,sense)
                if j<0:continue
                sig=max(stamp,t[j]);side=-depart
                if sig+LAT>=deadline:continue
                eid=f"{day}_{stamp}_{bank}_{sense:+d}"
                status,when=return_outcome(book,mid,j,end,side,level,step,deadline)
                remain=side*(level-mid[j])/(2*step)-.5
                unit=step/10.
                rows.append(dict(id=eid,day=day,scale=scale,symbol=source["symbol"],bank=bank,clock=name,kind=kind,
                                 center=level/20.,side=side,signal=sig,deadline=deadline,remain=remain,
                                 minutes=(deadline-sig)/MIN,peak=peak/(2*step),unit=unit,available_vol=band/10.,
                                 spread=(a[j]-b[j])/10.,returns=status if status>=0 else np.nan,return_ns=when))
                for capname,cap in (("clock",np.inf),("usd4",4.),("units4",4.*unit)):
                    cash,exit_ns,outcome,mae=contact(book,mid,j,end,sig,deadline,side,level,step,cap)
                    orders.append(dict(id=eid,scale=scale,policy_stop=capname,pnl=cash,end=exit_ns,
                                       outcome=outcome,mae=mae))
    return rows,orders,slots


def run():
    hist=DEST/"hist"; batches=DEST/"days"
    for folder in (hist,batches):folder.mkdir(parents=True,exist_ok=True)
    c=catalog()
    early={k:v for k,v in c.items()}
    for v in json.loads((OUT/"inputs/contract_census.json").read_text()):
        if v["matches_cache"] and v["source_condition"]=="available":c[v["date"]]=v
    history=[]
    for count,day in enumerate(sorted(c),1):
        cutoff=pd.Timestamp(day)-pd.Timedelta(days=14)
        history=[df for df in history if len(df) and df.day.iat[0]>=str(cutoff.date())]
        hfile=hist/(day+".parquet");done=batches/(day+".slots.parquet")
        if hfile.exists() and done.exists():
            history.append(pd.read_parquet(hfile));continue
        book=tape(day)
        frame=histograms(day,book,c[day]["symbol"])
        frame.to_parquet(hfile,compression="zstd",index=False)
        history.append(frame)
        df_rows,df_orders,df_slots=day_run(day,c[day],pd.concat(history,ignore_index=True),book)
        for tag,rec in (("signals",df_rows),("orders",df_orders),("slots",df_slots)):
            pd.DataFrame(rec).to_parquet(batches/(day+"."+tag+".parquet"),index=False,compression="zstd")
        if count%15==0 or day not in early:print(count,day,len(df_rows),flush=True)


if __name__=="__main__":run()
