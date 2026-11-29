"""Pre-October 2025 spot-only path teacher with strictly native GC executable validation."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from numba import njit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from threadpoolctl import threadpool_limits

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS,index_at
from experiments.poi_reversal_cost.report import account
from experiments.adaptive_poi_route.learn import daily_results
from .evaluate import totals,weeks
from .gc_scale import DEST
from .scaled_eval import data,period
from .spot_minutes import DEST as M1,CSV

MIN=60*NS
OUTPUT=DEST/"m1_teacher"
GEOM=["log_distance","log_time","distance_over_root_time","side"]
CATEG=["kind","clock"]
MICRO=[s+str(k) for k in (5,30) for s in ("drift","eff","range","flip","sma")]


@njit
def first_admissible(t,v,at,deadline,level,side,band):
    entry=v[at,3]
    risk=8*band
    hit_possible=False
    last=t[at]
    end=np.searchsorted(t,deadline)
    for j in range(at+1,end):
        if t[j]!=last+1:return -1
        last=t[j]
        op,hi,lo,close=v[j]
        if abs(op-level)<=band:return 1
        if side*(op-entry)<=-risk:return -1 if hit_possible else 0
        touch=lo<=level+band and hi>=level-band
        stop=side*((lo if side==1 else hi)-entry)<=-risk
        if stop:return -1 if hit_possible or touch else 0
        if min(abs(hi-level),abs(lo-level),abs(close-level))<=band:return 1
        hit_possible=hit_possible or touch
    if last!=deadline-1 or hit_possible:return -1
    return 0


def features(v,side,unit):
    """31 consecutive OHLC bars, in USD. The last one is fully closed by decision time."""
    if len(v)!=31 or not np.isfinite(v).all():return {name:np.nan for name in MICRO}
    ret={}
    for k in (5,30):
        win=v[-k:];c=v[-k-1:,3];d=np.diff(c)
        move=side*(c[-1]-c[0])
        nonzero=d[d!=0.]
        ret.update({f"drift{k}":move/unit,f"eff{k}":move/max(unit*.01,np.abs(d).sum()),
                    f"range{k}":(win[:,1].max()-win[:,2].min())/unit,
                    f"flip{k}":np.mean(nonzero[1:]*nonzero[:-1]<0) if len(nonzero)>1 else 0.,
                    f"sma{k}":side*(c[-1]-win[:,3].mean())/unit})
    return ret


def stage_m1():
    inputs=pd.read_parquet(M1/"scale/signals.parquet").query("scale=='prior_median_range' and bank=='clock' and day<'2025-10-01'")
    bars=pd.read_csv(CSV,usecols=["timestamp_ms","open","high","low","close"])
    t=bars.timestamp_ms.to_numpy()//60_000
    v=bars[["open","high","low","close"]].to_numpy();integer=np.rint(v*1000).astype(np.int64)
    rows=[]
    for r in inputs.itertuples():
        at=t.searchsorted(r.signal)-1
        assert t[at]==r.signal-1
        target=first_admissible(t,integer,at,r.signal+r.minutes,round(r.center*1000),r.side,round(r.unit*500))
        window=v[at-30:at+1] if at>=30 and t[at-30]==t[at]-30 else np.empty((0,4))
        rows.append(dict(id=r.id,target=target,**features(window,r.side,r.unit)))
    f=inputs.merge(pd.DataFrame(rows),on="id",validate="one_to_one")
    f.to_parquet(OUTPUT/"spot_training.parquet",index=False,compression="zstd")
    return f


def gc_windows(rows):
    records=[]
    for day,p in rows.groupby("day"):
        raw,t,b,a,seg=tape(day);mid=(b+a)/20.
        mins={}
        for r in p.itertuples():
            last=r.signal//MIN-1
            for m in range(last-30,last+1):
                if m in mins:continue
                lo=index_at(raw,t,seg,m*MIN)
                hi=index_at(raw,t,seg,(m+1)*MIN-1)
                if lo<0 or hi<0 or seg[hi]!=seg[lo]:
                    mins[m]=(np.nan,)*4;continue
                path=mid[lo:hi+1]
                mins[m]=(path[0],path.max(),path.min(),path[-1])
            bars=np.array([mins[m] for m in range(last-30,last+1)])
            records.append(dict(id=r.id,**features(bars,r.side,r.unit)))
    result=pd.DataFrame(records)
    result.to_parquet(OUTPUT/"gc_minute_features.parquet",index=False,compression="zstd")
    return result


def enrich(df):
    return df.assign(log_distance=np.log1p(df.remain.clip(lower=0)),
                     log_time=np.log1p(df.minutes),
                     distance_over_root_time=df.remain/np.sqrt(df.minutes.clip(lower=1/60)))


def model(micro):
    cols=GEOM+(MICRO if micro else [])
    num=Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler())])
    pre=ColumnTransformer([("numeric",num,cols),("categorical",OneHotEncoder(handle_unknown="ignore"),CATEG)])
    return Pipeline([("features",pre),("logit",LogisticRegression(C=.2,max_iter=300,solver="lbfgs"))])


def run():
    OUTPUT.mkdir(exist_ok=True)
    f=enrich(pd.read_parquet(OUTPUT/"spot_training.parquet") if (OUTPUT/"spot_training.parquet").exists() else stage_m1())
    s=pd.read_parquet(DEST/"scores.parquet").query("scale=='prior_median_range' and bank=='clock'").copy()
    support=pd.read_parquet(OUTPUT/"gc_minute_features.parquet") if (OUTPUT/"gc_minute_features.parquet").exists() else gc_windows(s)
    _,orders,slots=data()
    g=s.merge(support,on="id",validate="one_to_one").merge(orders.query("policy_stop=='units4' and scale=='prior_median_range'"),
        on=["id","scale"],validate="one_to_one")
    g=enrich(g);g["y"]=np.where(g.outcome<0,np.nan,g.outcome.eq(1).astype(float))
    known=f[f.target>=0]
    signs=[];metrics=[];accounts=[];weekrows=[];daysrows=[]
    with threadpool_limits(limits=1):
        for name,micro in (("geometry",False),("motion",True)):
            pre=known[known.day<"2023-01-01"];later=known[known.day>="2023-01-01"]
            estimator=model(micro).fit(pre,pre.target)
            prediction=estimator.predict_proba(later)[:,1]
            metrics.append(dict(model=name,period="spot_2023_to_2025Sep",n=len(later),predicted=prediction.mean(),rate=later.target.mean(),
                                brier=np.mean((later.target-prediction)**2),null_brier=np.mean((later.target-pre.target.mean())**2)))
            estimator=model(micro).fit(known,known.target)
            tr_prob=estimator.predict_proba(f)[:,1]
            cutoff=np.quantile(tr_prob,.25)
            p=g.copy();p["prob"]=estimator.predict_proba(g)[:,1]
            p["energy"]=p.prob*((p.remain*p.unit)-p.spread)-(1-p.prob)*4*p.unit
            p["breakeven"]=p.energy>0
            p["wide_teacher"]=p.prob>=cutoff
            signs.append(p[["id","day","signal","scale","bank","prob","energy","breakeven","wide_teacher"]].assign(model=name))
            for era,h in p.groupby("period"):
                valid=h[h.y.notna()]
                null=4/(4+valid.remain.clip(lower=.01))
                metrics.append(dict(model=name,period=era,n=len(valid),predicted=valid.prob.mean(),rate=valid.y.mean(),
                                    brier=((valid.y-valid.prob)**2).mean(),null_brier=((valid.y-null)**2).mean()))
                all_dates=sorted(slots.day.unique());dt=np.array(all_dates)[period(np.array(all_dates))==era]
                for rule in ("breakeven","wide_teacher"):
                    sub=h[h[rule]];ledger=account(sub)
                    daily=daily_results(ledger,dt);w=weeks(daily);tag=dict(period=era,model=name,rule=rule)
                    accounts.append(dict(**tag,spot_train_q25=cutoff,offered=len(h),selected=len(sub),**totals(daily,w,ledger)))
                    weekrows.append(w.reset_index().assign(**tag));daysrows.append(daily.reset_index().assign(**tag))
    pd.DataFrame(metrics).to_csv(OUTPUT/"calibration.csv",index=False)
    pd.DataFrame(accounts).to_csv(OUTPUT/"accounts.csv",index=False)
    pd.concat(signs).to_parquet(OUTPUT/"gc_predictions.parquet",index=False,compression="zstd")
    pd.concat(weekrows).to_csv(OUTPUT/"weekly.csv",index=False)
    pd.concat(daysrows).to_csv(OUTPUT/"daily.csv",index=False)


if __name__=="__main__":run()
