"""Mark the full GC position path at executable liquidation until the actual exit."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numba import njit
from .gru_initial import BASE,ROOT,NS,tape,index_at

ARMS=('parent','dollar4','g2','g4','real5')


@njit(cache=True,nogil=True)
def excursion(data,enter,finish,paid,side):
    raw,t,b,a,seg=data;i=index_at(raw,t,seg,enter);end=index_at(raw,t,seg,finish)
    if i<0 or end<i or seg[end]!=seg[i]:return np.full(5,np.nan)
    low=0.;high=0.;draw=0.;under=0.;cash=0.
    for j in range(i,end+1):
        cash=side*((b[j] if side==1 else a[j])/10.-paid)
        low=min(low,cash);high=max(high,cash);draw=max(draw,high-cash)
        if cash<0:
            nxt=finish if j==end else t[j+1];under+=(nxt-max(enter,t[j]))/NS
    return np.array([cash,low,high,draw,under])


def build(pair):
    day,g=pair;z=tape(day);rows=[];g=g.sort_values('entry')
    for r in g.itertuples():
        for arm in ARMS:
            finish=r.parent_exit if arm=='parent' else getattr(r,arm+'_end')
            cash,low,high,dd,under=excursion(z,r.entry,finish,r.entry_px,r.side);expected=getattr(r,arm)
            if np.isfinite(cash):
                assert np.isclose(cash,expected,atol=1e-8),(day,arm,expected,cash)
            rows.append(dict(day=day,entry=r.entry,arm=arm,exit=finish,low=low,high=high,draw=dd,under_min=under/60,cash=cash,
                held_min=(finish-r.entry)/60e9 if finish>=0 else np.nan))
    return rows


def report(f):
    cal=pd.read_csv(BASE/'calendar.csv').set_index('day');days=[]
    for day,r in cal.iterrows():
        z=f[f.day.eq(day)]
        for arm in ARMS:
            g=z[z.arm.eq(arm)].sort_values('entry');equity=0.;peak=0.;draw=0.;finite=r.parent_known and g.cash.notna().all()
            if finite:
                for v in g.itertuples():
                    draw=max(draw,peak-equity-v.low,v.draw);peak=max(peak,equity+v.high);equity+=v.cash
            days.append(dict(day=day,arm=arm,cash=equity if finite else np.nan,day_draw=draw if finite else np.nan,
                 under_hours=(g.under_min.sum()/60) if finite else np.nan))
    daily=pd.DataFrame(days);daily.to_csv(ROOT/'exposure_days.csv',index=False);rows=[]
    for tag,lo,hi in [('all','0000','9999'),('late','2026-06-01','9999')]:
        scope=daily[daily.day.between(lo,hi)];known=scope.pivot(index='day',columns='arm',values='cash').dropna().index
        dates=scope[scope.day.isin(known)];events=f[f.day.isin(known)]
        for arm in ARMS:
            g=events[events.arm.eq(arm)];ds=dates[dates.arm.eq(arm)]
            rows.append(dict(period=tag,arm=arm,days=len(known),positions=len(g),cash=ds.cash.sum(),median_under_hours=ds.under_hours.median(),
                median_day_draw=ds.day_draw.median(),p90_day_draw=ds.day_draw.quantile(.90),p95_day_draw=ds.day_draw.quantile(.95),max_day_draw=ds.day_draw.max(),
                median_adverse=-g.low.median(),p95_adverse=-g.low.quantile(.05),p99_adverse=-g.low.quantile(.01),max_adverse=-g.low.min()))
    pd.DataFrame(rows).to_csv(ROOT/'exposure.csv',index=False)


def run():
    arms=pd.read_parquet(ROOT/'paths.parquet');path=pd.read_parquet(BASE/'paths.parquet',columns=['entry','entry_px','parent_exit'])
    data=arms.merge(path,on='entry',validate='one_to_one')
    with ThreadPoolExecutor(2) as pool:f=pd.DataFrame([r for chunk in pool.map(build,data.groupby('day')) for r in chunk])
    f.to_parquet(ROOT/'exposure.parquet',index=False);report(f)


if __name__=='__main__':run()
