"""Bar-price proxy accounts with unknown coverage and interval-valued fills."""
import argparse
import json
import numpy as np
import pandas as pd
from numba import njit
from .minute_profiles import DEST,BANKS
from .minute_learning import FIELDS,FORECAST,METRICS

PERIODS=(("cal","2019-01-01","2021-12-31"),("late","2022-01-01","2025-09-30"),
    *((str(y),f"{y}-01-01",f"{y}-12-31") for y in range(2022,2026)))


@njit
def ledger(day,time,select,ends,status,low,high,cost,calendar_size,common):
    lower=np.zeros(calendar_size); upper=np.zeros(calendar_size)
    attempts=np.zeros(calendar_size,np.int32)
    unknown=np.zeros(calendar_size,np.int32); both=np.zeros(calendar_size,np.int32)
    free=-1
    prev=-1
    for i in range(len(select)):
        d=day[i]
        if d!=prev:
            prev=d;free=-1
        action=select[i]
        if action<0 or time[i]<free: continue
        k=status[i,action]
        if common:
            free=max(ends[i,0],ends[i,1]) if min(status[i,0],status[i,1])>0 else np.iinfo(np.int64).max
        else:
            free=ends[i,action] if k>0 else np.iinfo(np.int64).max
        if k==5: continue
        attempts[d]+=1
        if k==0:
            lower[d]=np.nan;upper[d]=np.nan;unknown[d]+=1
        else:
            lower[d]+=low[i,action]-cost;upper[d]+=high[i,action]-cost
            both[d]+=int(k==4)
    return lower,upper,attempts,unknown,both


def choices(f,p):
    ev=p[["back_net_low","away_net_low"]].to_numpy()
    prob=p[["back_take_low","away_take_low"]].to_numpy()
    arm=ev.argmax(axis=1)
    positive=ev.max(axis=1)>0
    place=f.minute.to_numpy(dtype=np.uint64)
    random=((place*np.uint64(11400714819323198485))>>np.uint64(63)).astype(int)
    valid=np.isfinite(ev).all(axis=1)
    def gate(a,mask):
        return np.where(mask&valid,a,-1)
    yield "positive_pay",gate(arm,positive),False
    yield "choose_pay",gate(arm,True),False
    yield "choose_hit",gate(prob.argmax(axis=1),True),False
    yield "return",gate(0,True),False
    yield "extend",gate(1,True),False
    yield "wait",gate(-1,True),False
    for name,a in (("model",arm),("random",random),("return",0),("extend",1)):
        yield "same_slots_"+name,gate(a,positive),True


def grouped(s):
    g=s.groupby(s.index.to_period("W-SUN"))
    return g.sum().where(g.count()==g.size())


def analyze(frame,split,a,b):
    part=frame.loc[a:b]
    if part.empty:return None
    wlo=grouped(part.lower);whi=grouped(part.upper)
    both=part.ambiguous.sum()
    return dict(split=split,days=len(part),orders=int(part.orders.sum()),two_days=int((part.orders>=2).sum()),
        days_known=part.lower.count(),days_positive=(part.lower>0).sum(),day_med=part.lower.median(),
        lower_sum=part.lower.sum(min_count=len(part)),lower_settled=part.lower.sum(),
        upper_settled=part.upper.sum(),ambiguous=both,unknown=part.unknown.sum(),
        weeks=len(wlo),weeks_known=wlo.count(),week_med=wlo.median(),week_med_upper=whi.median(),
        weeks_positive_lower=(wlo>0).sum(),weeks_positive_upper=(whi>0).sum(),weeks_flat=(wlo==0).sum(),
        worst_week=wlo.min(),worst_day=part.lower.min())


def evaluate(name,forecasts,record_daily):
    run=METRICS
    run.mkdir(exist_ok=True)
    out=run/(name+"_scores.csv")
    if out.is_file():return
    f=pd.read_parquet(DEST/"profiles.parquet")
    days=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(DEST/"calendar.csv").day)).sort_values()
    p=forecasts
    f=f.merge(p,on=["day","minute","bank"],validate="one_to_one",sort=False)
    results=[];daily=[];metrics=[]
    for bank in BANKS:
        g=f[f.bank==bank].sort_values("minute")
        d=np.searchsorted(days.to_numpy(),pd.to_datetime(g.day).to_numpy())
        t=g.minute.to_numpy()
        s=g[["back_status","away_status"]].to_numpy(dtype=int)
        end=g[["back_end","away_end"]].to_numpy(dtype=np.int64)
        low=g[["back_low","away_low"]].to_numpy();high=g[["back_high","away_high"]].to_numpy()
        for label,a,b in PERIODS:
            mm=g.day.between(a,b)
            for arm in ("back","away"):
                mask=mm&g[arm+"_status"].isin([1,2,3,4])
                sub=g[mask]
                if len(sub)==0:continue
                real=sub[arm+"_status"].eq(1).astype(float)
                prob=sub[arm+"_take_low"].clip(0,1)
                pay=(sub[arm+"_low"]-.45)/sub.risk
                metrics.append(dict(bank=bank,split=label,arm=arm,n=len(sub),
                    hit_rate=real.mean(),brier=np.mean((prob-real)**2),
                    prob_rank=prob.corr(real,method="spearman"),pay_rank=pay.corr(sub[arm+"_net_low"],method="spearman"),
                    prob_mean=prob.mean(),pay_mean=pay.mean()))
        for strategy,actions,common in choices(g,g):
            for fee in ((.4,.45,.5) if strategy=="positive_pay" else (.45,)):
                columns=ledger(d,t,actions,end,s,low,high,fee,len(days),common)
                frame=pd.DataFrame(dict(zip(["lower","upper","orders","unknown","ambiguous"],columns)),index=days)
                for split,a,b in PERIODS:
                    result=analyze(frame,split,a,b)
                    if result is not None:
                        results.append(dict(bank=bank,strategy=strategy,cost=fee,**result))
                if record_daily and fee==.45:
                    daily.append(frame.loc["2019-01-01":].rename_axis("day").reset_index().assign(bank=bank,strategy=strategy))
    pd.DataFrame(metrics).to_csv(run/(name+"_forecast.csv"),index=False)
    if daily:pd.concat(daily).to_parquet(run/(name+"_daily.parquet"),index=False,compression="zstd")
    pd.DataFrame(results).to_csv(out,index=False)


def run(ensemble_only):
    target=FORECAST
    receipts=sorted(target.glob("*_receipt.json"))
    groups={}
    for path in receipts:
        info=json.loads(path.read_text())
        name=path.name.removesuffix("_receipt.json")
        for clock in ("frozen","weekly","daily"):
            pred=target/(name+"_"+clock+".parquet")
            key=(info["pre_end"],info["variant"],info["width"],info["epochs"],clock)
            groups.setdefault(key,[]).append(pred)
            if not ensemble_only:evaluate(name+"_"+clock,pd.read_parquet(pred),False)
    for key,files in groups.items():
        if len(files)<3:continue
        frame=pd.read_parquet(files[0])
        values=frame[list(FIELDS)].to_numpy(dtype=float)
        for path in files[1:]:
            other=pd.read_parquet(path)
            assert frame[["day","bank","minute"]].equals(other[["day","bank","minute"]])
            values+=other[list(FIELDS)].to_numpy()
        frame[list(FIELDS)]=values/len(files)
        name="_".join(map(str,key))+f"_ensemble{len(files)}"
        evaluate(name,frame,True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ensemble-only",action="store_true")
    run(parser.parse_args().ensemble_only)
