"""Exploratory scale intervention after the nominal-dollar backcast."""
from collections import deque
import numpy as np
import pandas as pd

from .evaluate import forecast
from .spot_minutes import CSV,DEST,SCALE,clocks,first_close_signal,future_bounds


def windows(day,t,v):
    result=[]
    for clock,_ in clocks(day)[:-1]:
        for bank,start in ((0,clock),(1,clock-20)):
            i=t.searchsorted(start);j=t.searchsorted(start+5)
            if j-i==5 and t[i]==start and t[j-1]==start+4:
                w=v[i:j]
                result.append([clock+5,bank,w[:,2].min(),w[:,1].max(),*w[:,3]])
    return result


def grid(past,u,price):
    n=len(past)
    if not n:return
    # Integer nearest bucket, half-up. Keep the smallest tied mode for the dwell proxy.
    cells=(2*past[:,2:]+u)//(2*u)
    c=cells[:,2:];f=(c[:,None,:]==c[:,:,None]).sum(axis=1)
    modal=np.where(f==f.max(axis=1)[:,None],c,np.iinfo(np.int64).max).min(axis=1)
    p=np.column_stack([cells[:,:2],modal]).ravel()*u
    published=np.repeat(past[:,0],3);bank=np.repeat(past[:,1],3)
    kind=np.tile(np.array(["low","high","dwell"]),n)
    for bank_id,bank_name in [(0,"clock"),(1,"shift"),(2,"grid5")]:
        for d in (-1,1):
            if bank_id==2:
                step=10*u
                lo=(price+4*u+step-1)//step*step if d>0 else (price-4*u)//step*step
                if d*(lo-price)<=24*u:yield bank_name,int(lo),"grid"
                continue
            z=d*(p-price)
            mask=(bank==bank_id)&(z>=4*u)&(z<=24*u)
            if not mask.any():continue
            distance=z[mask].min()
            cell=mask&(z==distance)
            last=cell&(published==published[cell].max())
            k=kind[last]
            yield bank_name,int(price+d*distance),k[0] if np.all(k==k[0]) else "mixed"


def run():
    m=pd.read_csv(CSV,usecols=["timestamp_ms","open","high","low","close"])
    t=m.timestamp_ms.to_numpy()//60000
    v=np.rint(m[["open","high","low","close"]].to_numpy()*SCALE).astype(np.int64)
    del m
    tr=np.maximum(v[:,1],np.r_[v[0,3],v[:-1,3]])-np.minimum(v[:,2],np.r_[v[0,3],v[:-1,3]])
    pool=deque();records=[];risk=[];dates=[]
    for date in pd.bdate_range("2012-12-17","2026-09-10"):
        day=str(date.date());monday=date-pd.Timedelta(days=date.weekday()+7)
        while pool and pool[0][0]<monday:pool.popleft()
        pool.append((date,windows(day,t,v)))
        if day<"2013-01-01":continue
        marks=np.array([r for _,block in pool for r in block],np.int64)
        if not len(marks):continue
        clocks_today=clocks(day)
        london=pd.Timestamp(day+" 08:00",tz="Europe/London").value//60_000_000_000
        day_known=False
        for (start,name),(deadline,_) in zip(clocks_today,clocks_today[1:]):
            origin=start+5
            if origin<london or origin>=deadline:continue
            i=t.searchsorted(origin)-1
            if i<60 or t[i]!=origin-1 or t[i-60]!=origin-61:continue
            median=float(np.median(tr[i-59:i+1]))
            if median<=0:continue
            day_known=True
            risk.append(dict(day=day,clock=name,unit=median/SCALE))
            past=marks[marks[:,0]<=origin]
            for scale,u in (("dollars",500),("prior_median_range",max(1,int(np.rint(median/2))))):
                for bank,cell,kind in grid(past,u,v[i,3]):
                    touch,depart,sig,sign,peak,clean=first_close_signal(t,v,origin,deadline,cell,u)
                    if sig<0:continue
                    lo,hi,_,gap,_=future_bounds(t,v,sig,deadline,cell,u)
                    remain=sign*(v[sig,3]-cell)-u
                    records.append(dict(day=day,clock=name,origin=origin,id=f"{day}_{origin}_{bank}_{cell}_{scale}",
                                        scale=scale,unit=2*u/SCALE,observed_volatility=median/SCALE,
                                        bank=bank,center=cell/SCALE,kind=kind,signal=t[sig]+1,minutes=deadline-t[sig]-1,
                                        side=-sign,remain=remain/(2*u),remain_usd=remain/SCALE,clean=clean,lower=lo,upper=hi,gap=gap))
        if day_known:dates.append(day)
    root=DEST/"scale";root.mkdir(exist_ok=True)
    f=pd.DataFrame(records)
    assert f.id.is_unique
    # The nominal arm must exactly reproduce matching identities and bounds in the original study.
    old=pd.read_parquet(DEST/"signals.parquet")
    nom=f.query("scale=='dollars'").copy()
    ref=old.set_index(["day","origin","bank","center","signal"]).sort_index()
    iso=nom.set_index(["day","origin","bank","center","signal"]).sort_index()
    assert iso.index.isin(ref.index).all() and len(iso)>0
    for col in ("lower","upper","clean","kind"):
        assert np.array_equal(iso[col],ref.loc[iso.index,col]),col
    f,th,_=forecast(f)
    for freq,cut in th["geometry"].items():f[freq]=f.geometry>=cut
    f["all"]=True
    period=lambda d:np.select([d<"2025-01-01",d<"2025-10-01"],["2013_2024","2025JanSep"],"GC_calendar")
    f["period"]=period(f.day)
    dates=pd.Series(dates)
    rows=[]
    for (p,bank,scale),g in f.groupby(["period","bank","scale"]):
        dts=dates[period(dates)==p]
        for plan in ("all","wide","strict"):
            sub=g[g[plan]]
            daily=sub.groupby("day").size().reindex(dts,fill_value=0)
            rows.append(dict(period=p,bank=bank,scale=scale,plan=plan,supported_days=len(dts),n=len(sub),days_two=daily.ge(2).sum(),
                             per_day=len(sub)/len(dts),rate_lower=sub.lower.mean(),rate_upper=sub.upper.mean(),
                             unit_median=sub.unit.median(),observed_volatility=sub.observed_volatility.median(),
                             median_opportunity_usd=sub.remain_usd.median(),under_fifty_cents=sub.remain_usd.le(.5).mean()))
    f.to_parquet(root/"signals.parquet",index=False,compression="zstd")
    pd.DataFrame(risk).to_parquet(root/"asof_vol.parquet",index=False,compression="zstd")
    pd.DataFrame(rows).to_csv(root/"summary.csv",index=False)


if __name__=="__main__":
    run()
