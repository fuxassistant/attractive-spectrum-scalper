"""Reconstruct core and cross-asset features independently for every overlapping saved clock."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from experiments.sixhour_lab.legacy_gc import upstream
from .day_feature import MIN,OUT,compare
from .market import commands,RUN
from ..spot_minutes import CSV


def core(raw,source,ids):
    t=raw.timestamp_ms.to_numpy(np.int64);c=raw.close.to_numpy()
    idx=np.searchsorted(t,source.time[ids]-MIN)
    np.testing.assert_array_equal(t[idx]+MIN,source.time[ids])
    hi=raw.high.to_numpy();lo=raw.low.to_numpy()
    def prior_window(lag,shift):
        kernel=idx[:,None]-shift-np.arange(lag-1,-1,-1)
        valid=t[kernel[:,-1]]-t[kernel[:,0]]==(lag-1)*MIN
        return kernel,valid
    def average(n,shift):
        ix,good=prior_window(n,shift)
        return np.where(good,np.mean(c[ix],axis=1),np.nan),np.where(good,np.std(c[ix],axis=1,ddof=0),np.nan)
    j,good=prior_window(20,1)
    good&=t[idx]-t[idx-21]==21*MIN
    true_ranges=np.maximum(hi[j]-lo[j],np.maximum(abs(hi[j]-c[j-1]),abs(lo[j]-c[j-1])))
    atr=np.where(good,true_ranges.mean(axis=1),np.nan)
    checks=[compare("source_atr_prior20",source.atr[ids],atr)]
    x={};mid=c[idx]
    for period in [*range(3,61,3),*range(70,121,10)]:
        avg,std=average(period,0);old,_=average(period,3)
        x[f"line_{period}_z"]=np.divide(mid-avg,2*std,out=np.full(len(idx),np.nan),where=std>5e-9)
        x[f"line_{period}_slope3_atr"]=np.where(t[idx]-t[idx-3]==3*MIN,(avg-old)/atr,np.nan)
        x[f"line_{period}_halfwidth_atr"]=2*std/atr
    for lookback in (3,6,15):
        x[f"price_return{lookback}_atr"]=np.where(t[idx]-t[idx-lookback]==lookback*MIN,(mid-c[idx-lookback])/atr,np.nan)
    x["price_atr_fraction"]=atr/mid
    actual=t[idx]+MIN
    minute=(actual//MIN)%1440
    x["clock_sin"]=np.sin(2*np.pi*minute/1440);x["clock_cos"]=np.cos(2*np.pi*minute/1440)
    stamp=pd.to_datetime(actual,unit="ms",utc=True)
    l=stamp.tz_convert("Europe/London");n=stamp.tz_convert("America/New_York")
    lon=(l.hour>=8)&(l.hour<17)&(l.weekday<5);ny=(n.hour>=8)&(n.hour<17)&(n.weekday<5)
    x["phase_london"]=lon&~ny;x["phase_newyork"]=ny&~lon;x["phase_overlap"]=lon&ny
    x["source_gap"]=t[idx]-t[idx-1]!=MIN
    return x,checks


def external_one(path,clocks,orientation):
    columns=["timestamp_ms","close"]
    # A contiguous interval of calendar days covers all lookback windows used below.
    left=clocks.min()-7*86400*1000;right=clocks.max()
    pieces=[]
    for chunk in pd.read_csv(path,usecols=columns,chunksize=150000):
        if chunk.timestamp_ms.iat[0]>right:break
        q=chunk[chunk.timestamp_ms.between(left,right)]
        if len(q):pieces.append(q)
    if not pieces:
        return np.full((len(clocks),6),np.nan),np.full(len(clocks),np.nan)
    f=pd.concat(pieces,ignore_index=True)
    ts=f.timestamp_ms.to_numpy();prices=f.close.to_numpy();ld=np.log(prices)
    u=pd.to_datetime(ts,unit="ms",utc=True);pv=pd.Series(prices,index=u)
    sigma={k:pv.rolling(pd.Timedelta(minutes=k),min_periods=int(k*.2)).std(ddof=0).to_numpy() for k in (60,240,960)}
    mean=pv.rolling(pd.Timedelta(minutes=60),min_periods=12).mean().to_numpy()
    logret=np.r_[np.nan,np.diff(ld)]
    logret[np.r_[False,np.diff(ts)!=180000]]=np.nan
    return_sd=pd.Series(logret,index=u).rolling(pd.Timedelta(minutes=480),min_periods=80).std(ddof=0).to_numpy()
    ci60=np.clip((.85-sigma[60]/np.maximum(sigma[240],1e-12))/.60,0.,1.5)
    ci240=np.clip((.85-sigma[240]/np.maximum(sigma[960],1e-12))/.60,0.,1.5)
    lag6=np.searchsorted(ts,ts-6*MIN);lag12=np.searchsorted(ts,ts-12*MIN)
    ret=np.divide(ld-ld[lag6],return_sd*np.sqrt(2),out=np.full(len(ts),np.nan),where=(ts-ts[lag6]==6*MIN)&(return_sd>1e-12))
    torsion=np.where(ts-ts[lag12]==12*MIN,(ci240-ci240[lag12])-(ci60-ci60[lag12]),np.nan)
    out=np.column_stack([ret*orientation,abs(ret),ci60,ci240,torsion,orientation*(prices-mean)/np.maximum(2*sigma[60],1e-12)])
    # Each foreign M3 bar is visible only when it has closed.
    idx=(ts+3*MIN).searchsorted(clocks,"right")-1
    idx_clip=np.maximum(idx,0)
    elapsed=(clocks-ts[idx_clip]-3*MIN)/MIN
    known=(idx>=0)&(elapsed>=0)&(elapsed<=3)
    return np.where(known[:,None],out[idx_clip],np.nan),np.where(known,elapsed,np.nan)


def external(data,ids,raw_gold,receipt_delay_ms=0):
    root=Path(json.loads((RUN/"run_contract.json").read_text())["config"]["external"])
    symbols={"fx":[("eurusd__EURUSD",1),("usdjpy__USDJPY",-1)],"metals":[("xagusd__XAGUSD",1),("xptusd__XPTUSD",1)],
        "equity":[("us500___USSPX500",1),("nas100___USNDAQ100",1)],"energy":[("brent__BRENT",1),("wti__WTI",1)]}
    x={};masks=[]
    for family,pairs in symbols.items():
        src=[external_one(root/(f+"__m3_full.csv"),data.time[ids]-receipt_delay_ms,orient) for f,orient in pairs]
        cube=np.stack([s[0] for s in src])
        count=np.isfinite(cube).sum(axis=0)
        value=np.divide(np.nansum(cube,axis=0),count,out=np.full(count.shape,np.nan),where=count>0)
        age=np.stack([s[1] for s in src])
        for k,suffix in enumerate(("return6","activity6","compression60","compression240","torsion12","position60")):
            x[f"external_{family}_{suffix}"]=value[:,k]
        x[f"external_{family}_coverage"]=count[:,0]/2
        x[f"external_{family}_age_minutes"]=np.where(np.isfinite(age),age,0.).max(axis=0)
        masks.append(dict(family=family,clocks=len(ids),both_foreign_quotes_missing=np.isnan(age).all(axis=0).sum(),
            zero_age_and_zero_return_coverage=((x[f"external_{family}_age_minutes"]==0)&(count[:,0]==0)).sum()))
    for tag,subset in (("all",("fx","metals","equity","energy")),("nonmetal",("fx","equity","energy"))):
        beta=data.manifest["expected_reaction"][tag]["coefficients"]
        terms=np.stack([x[f"external_{fam}_return6"] for fam in subset],axis=1)
        expectation=terms@beta[1:]+beta[0]
        x[f"external_expected_{tag}_return6_atr"]=expectation
        x[f"external_residual_{tag}_return6_atr"]=raw_gold-expectation
    return x,masks


def run():
    data=upstream();f=commands("enriched_adaptive");ids=np.searchsorted(data.time,f.available_ms)
    first=data.time[ids[0]]-24*60*MIN;last=data.time[ids[-1]]
    pieces=[]
    for chunk in pd.read_csv(CSV,usecols=["timestamp_ms","high","low","close"],chunksize=100_000):
        if chunk.timestamp_ms.iat[0]>last:break
        q=chunk[chunk.timestamp_ms.between(first,last)]
        if len(q):pieces.append(q)
    raw=pd.concat(pieces,ignore_index=True)
    x,checks=core(raw,data,ids);ext,ages=external(data,ids,x["price_return6_atr"]);x.update(ext)
    for name,pred in x.items():
        checks.append(compare(name,data.X[ids,data.manifest["feature_names"].index(name)],pred))
    pd.DataFrame(checks).to_csv(OUT/"family_checks.csv",index=False)
    pd.DataFrame(ages).to_csv(OUT/"foreign_age_meaning.csv",index=False)
    all_summary=[]
    mat=np.asarray(data.X[ids])
    for i,name in enumerate(data.manifest["feature_names"]):
        z=mat[:,i];ok=z[np.isfinite(z)]
        qq=(np.quantile(ok,[0,.01,.5,.99,1]) if len(ok) else np.full(5,np.nan))
        all_summary.append(dict(name=name,known=len(ok),missing=len(z)-len(ok),minimum=qq[0],p01=qq[1],median=qq[2],
            p99=qq[3],maximum=qq[4],outside_raw_clip=(np.abs(ok)>10000).sum()))
    pd.DataFrame(all_summary).to_csv(OUT/"all_215_distributions.csv",index=False)


if __name__=="__main__":run()
