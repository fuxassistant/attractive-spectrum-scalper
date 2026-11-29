"""Equal-distance directional race for the adaptive unit on spot bars and native GC quotes."""
import argparse

import numpy as np
import pandas as pd
from numba import njit

from experiments.adaptive_poi_route.learn import daily_results
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from experiments.poi_reversal_cost.report import account
from .evaluate import totals,weeks
from .gc_scale import DEST
from .spot_minutes import CSV,DEST as M1

ROOT=DEST/"equal_race"


@njit
def candle_race(t,bars,at,deadline,side,distance):
    middle=bars[at,3];result=0;last=t[at];positive=negative=False
    for j in range(at+1,np.searchsorted(t,deadline)):
        if t[j]!=last+1 and result==0:result=-1
        last=t[j]
        op,hi,lo,_=bars[j]
        open_signed=side*(op-middle)
        a=side*((hi if side==1 else lo)-middle)>=distance
        b=side*((lo if side==1 else hi)-middle)<=-distance
        positive=positive or a;negative=negative or b
        if result!=0:continue
        if open_signed>=distance:result=1
        elif open_signed<=-distance:result=2
        elif a and b:result=3
        elif a:result=1
        elif b:result=2
    if result==0 and last!=deadline-1:result=-1
    return result,positive,negative


def summary(p):
    known=p[p.outcome.isin([0,1,2])]
    decisive=known[known.outcome>0]
    return dict(candidates=len(p),toward_first=p.outcome.eq(1).sum(),away_first=p.outcome.eq(2).sum(),
                timeout=p.outcome.eq(0).sum(),missing_before_order=p.outcome.eq(-1).sum(),
                within_bar_order_unknown=p.outcome.eq(3).sum(),conditional_toward=decisive.outcome.eq(1).mean(),
                toward_at_some_time=p.toward.mean(),away_at_some_time=p.away.mean(),both_observed=(p.toward&p.away).mean())


def spot():
    x=pd.read_parquet(M1/"scale/signals.parquet").query("scale=='prior_median_range' and bank=='clock'")
    df=pd.read_csv(CSV,usecols=["timestamp_ms","open","high","low","close"])
    times=df.timestamp_ms.to_numpy()//60_000
    v=np.rint(df[["open","high","low","close"]].to_numpy()*1000).astype(np.int64)
    rows=[]
    for r in x.itertuples():
        i=times.searchsorted(r.signal)-1
        assert times[i]+1==r.signal and r.remain_usd>0
        out,a,b=candle_race(times,v,i,r.signal+r.minutes,r.side,round(r.remain_usd*1000))
        rows.append(dict(id=r.id,day=r.day,period=r.period,wide=r.wide,strict=r.strict,outcome=out,toward=a,away=b))
    f=pd.DataFrame(rows);f["all"]=True
    f.to_parquet(ROOT/"spot_paths.parquet",index=False,compression="zstd")
    rows=[dict(period=era,plan=plan,**summary(p[p[plan]])) for era,p in f.groupby("period") for plan in ("all","wide","strict")]
    pd.DataFrame(rows).to_csv(ROOT/"spot_rates.csv",index=False)


@njit
def native_race(book,signal,deadline,side,distance):
    raw,t,b,a,seg=book;i=index_at(raw,t,seg,signal)
    center=(b[i]+a[i])/20.
    valid=index_at(raw,t,seg,deadline-1)
    full=valid>=0 and seg[valid]==seg[i]
    result=0;when=deadline;positive=negative=False
    for j in range(i,np.searchsorted(t,deadline,"left")):
        if seg[j]!=seg[i]:break
        d=side*((b[j]+a[j])/20.-center)
        if d>=distance-1e-8:
            positive=True
            if result==0:when=max(t[j],signal);result=1
        elif d<=-distance+1e-8:
            negative=True
            if result==0:when=max(t[j],signal);result=2
        if positive and negative:break
    if result==0 and not full:result=-1
    if result<0:return result,positive,negative,False,np.nan,np.nan,-1
    fill=index_at(raw,t,seg,signal+LAT);leave_time=max(when,signal+LAT)+LAT
    leave=index_at(raw,t,seg,leave_time)
    if min(fill,leave)<0 or seg[fill]!=seg[i] or seg[leave]!=seg[i]:return result,positive,negative,full,np.nan,np.nan,-1
    long=(b[leave]-a[fill])/10.;short=(b[fill]-a[leave])/10.
    assert abs(long+short+(a[fill]-b[fill]+a[leave]-b[leave])/10.)<1e-8
    return result,positive,negative,full,long if side==1 else short,short if side==1 else long,leave_time


def gc():
    f=pd.read_parquet(DEST/"scores.parquet").query("scale=='prior_median_range' and bank=='clock'")
    rows=[]
    for day,g in f.groupby("day"):
        book=tape(day)
        for r in g.itertuples():
            out,a,b,whole,toward,away,end=native_race(book,r.signal,r.deadline,r.side,r.remain*r.unit)
            rows.append(dict(id=r.id,day=day,period=r.period,signal=r.signal,wide=r.wide,strict=r.strict,
                             outcome=out,toward=a,away=b,whole=whole,cash_toward=toward,cash_away=away,end=end))
    x=pd.DataFrame(rows);x["all"]=True
    x.to_parquet(ROOT/"gc_paths.parquet",index=False,compression="zstd")
    rates=[];stats=[]
    from .scaled_eval import data,period
    slots=data()[2];dates=np.array(sorted(slots.day.unique()))
    for era,g in x.groupby("period"):
        for plan in ("all","wide","strict"):
            q=g[g[plan]]
            rates.append(dict(period=era,plan=plan,**summary(q)))
            for direction in ("toward","away"):
                ledger=account(q.assign(pnl=q["cash_"+direction]))
                d=daily_results(ledger,dates[period(dates)==era]);w=weeks(d)
                stats.append(dict(period=era,plan=plan,direction=direction,**totals(d,w,ledger)))
    pd.DataFrame(rates).to_csv(ROOT/"gc_rates.csv",index=False)
    pd.DataFrame(stats).to_csv(ROOT/"gc_accounts.csv",index=False)


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    parser=argparse.ArgumentParser();parser.add_argument("lane",choices=["spot","gc"])
    (spot if parser.parse_args().lane=="spot" else gc)()
