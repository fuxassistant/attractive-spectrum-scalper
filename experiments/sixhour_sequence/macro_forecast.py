"""Can quotes available one second before the announcement predict a ten-second execution shock?"""
import json

import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS
from .dataset import OUT
from .macro_compute import risk_window,calendar as session_calendar
from .macro_schedule import DISCOVERY,TZ,overlay


METRICS=["midrange","max_spread","median_spread","max_100ms_exit_move","max_100ms_roundtrip_loss"]


def build_prefix(existing=None):
    market=pd.read_parquet(OUT/"macro_native_windows.parquet")
    market=market[market.span.eq(10)&market.period.eq("after")].copy()
    market.sort_values("schedule",inplace=True)
    # For overlapping placebos, keep one cash-independent timestamp and all its source-group memberships.
    cases={}
    for t,g in market.groupby("time_ns"):
        event=g[g.schedule.eq("actual")]
        families=event.family.tolist()
        row=g.iloc[0]
        cases[t]=dict(time_ns=t,day=row.day,groups="|".join(sorted(set(g.source_day))),event=bool(len(event)),
                      is_fomc="FOMC" in families,is_jobs="Employment Situation" in families,
                      matched=True,two_clocks=False,**{"post_"+k:row[k] for k in METRICS})
    for day in session_calendar().day:
        for hour in ["08:30","14:00"]:
            t=pd.Timestamp(day+" "+hour,tz=TZ).value
            if t not in cases:
                cases[t]=dict(time_ns=t,day=day,groups=day,event=False,is_fomc=False,is_jobs=False,
                              matched=False,two_clocks=True)
            cases[t]["two_clocks"]=True
    base=pd.DataFrame(cases.values())
    published=overlay().query("schedule=='actual'").set_index("time_ns").family
    declared=base.time_ns.map(published)
    base["event"]=declared.notna()
    base["is_fomc"]=declared.eq("FOMC")
    base["is_jobs"]=declared.eq("Employment Situation")
    # Membership and scheduled-event flags are available even when the subsequent market is unknown.
    pending=base if existing is None else base[~base.time_ns.isin(existing.time_ns)]
    state=[]
    for n,(day,g) in enumerate(pending.groupby("day"),1):
        native=tape(day)
        for r in g.itertuples():
            guard=r.time_ns-NS
            obs=risk_window(native,guard,10,False)
            post=risk_window(native,r.time_ns,10,True)
            if r.matched and np.isfinite(r.post_midrange):
                np.testing.assert_allclose([post[k] for k in METRICS],[getattr(r,"post_"+k) for k in METRICS],atol=1e-8)
            state.append(dict(time_ns=r.time_ns,available_until=guard,known_prefix=bool(obs),known_post=bool(post),
                              **{"pre_"+k:v for k,v in obs.items()},**{"post_"+k:v for k,v in post.items()}))
        if n%40==0:print("risk forecast native dates",n,flush=True)
    evaluated=pd.DataFrame(state)
    if existing is not None:
        keep=["time_ns","available_until","known_prefix","known_post",*["pre_"+k for k in METRICS],*["post_"+k for k in METRICS]]
        evaluated=pd.concat([existing[keep],evaluated],ignore_index=True)
    return base.drop(columns=["post_"+k for k in METRICS]).merge(evaluated,on="time_ns",validate="one_to_one")


def score_cohort(f,cohort,attribute=False):
    f=f[f.known_prefix&f.known_post&f[cohort]].copy()
    assert np.all(f.available_until==f.time_ns-NS) and f.time_ns.is_unique
    threshold_date="2026-04-01"
    groups=f.groups.str.split("|",regex=False)
    train=(f.day<threshold_date)&groups.map(lambda v:all(x<threshold_date for x in v))
    test=(f.day>=threshold_date)&groups.map(lambda v:all(x>=threshold_date for x in v))
    discovery=groups.map(lambda z:bool(set(z)&DISCOVERY))
    if cohort=="two_clocks":
        train=f.day<threshold_date;test=~train;discovery=f.day.isin(DISCOVERY)
    assert f.time_ns[train].max()+10*NS<f.available_until[test].min()
    wall=pd.to_datetime(f.time_ns,utc=True).dt.tz_convert(TZ)
    minute=wall.dt.hour*60+wall.dt.minute
    clock=np.column_stack([np.sin(minute*2*np.pi/1440),np.cos(minute*2*np.pi/1440)])
    calendar=f[["is_fomc","is_jobs"]].to_numpy(dtype=float)
    known=np.log1p(f[["pre_"+k for k in METRICS]].to_numpy())
    modes=dict(clock=clock,calendar=np.column_stack([clock,calendar]),quotes=np.column_stack([clock,known]),
               calendar_quotes=np.column_stack([clock,calendar,known]))
    if attribute:
        minute_path=f[["flips_sec","spread_changes_sec","gross_sec"]].to_numpy()
        path=np.column_stack([np.log1p(np.nan_to_num(minute_path)),np.isfinite(minute_path)])
        spread=known[:,[METRICS.index("max_spread"),METRICS.index("median_spread")]]
        amplitude=known[:,[METRICS.index("midrange")]]
        modes=dict(range_only=np.column_stack([clock,amplitude]),spread_only=np.column_stack([clock,spread]),
                   flicker_only=np.column_stack([clock,path]),calendar_range=np.column_stack([clock,calendar,amplitude]),
                   calendar_spread=np.column_stack([clock,calendar,spread]),
                   calendar_flicker=np.column_stack([clock,calendar,path]),
                   calendar_quotes_detail=np.column_stack([clock,calendar,known,path]))
    rows=[];scored=[];limits={}
    for metric in ["midrange","max_100ms_roundtrip_loss"]:
        vals=f["post_"+metric].to_numpy()
        threshold=np.quantile(vals[train&~f.event],.9)
        limits[metric]=float(threshold)
        y=(vals>threshold+1e-8).astype(int)
        const=y[train].mean()
        for model,raw in modes.items():
            center=np.median(raw[train],axis=0);width=np.maximum(.2,np.std(raw[train],axis=0))
            x=np.clip((raw-center)/width,-7,7)
            m=LogisticRegression(C=.5,max_iter=400).fit(x[train],y[train])
            prob=m.predict_proba(x)[:,1]
            for scope,mask in [("all_test",test),("exclude_discovery",test&~discovery),
                               ("real_only",test&f.event),("placebo_only",test&~f.event)]:
                z=y[mask];q=prob[mask]
                rows.append(dict(cohort=cohort,target=metric,model=model,scope=scope,n=len(q),events=f.event[mask].sum(),
                                 stress=z.sum(),base_rate=z.mean(),forecast=q.mean(),train_constant=const,
                                 q90_train_placebo=threshold,brier=np.mean((q-z)**2),
                                 constant_brier=np.mean((const-z)**2),
                                 auc=roc_auc_score(z,q) if len(set(z))==2 else np.nan))
            rec=f.loc[test,["groups","day","time_ns","available_until","event","is_fomc","is_jobs"]].copy()
            rec["cohort"]=cohort;rec["target"]=metric;rec["model"]=model;rec["actual"]=y[test];rec["p"]=prob[test]
            scored.append(rec)
    receipt=dict(train_times=int(train.sum()),test_times=int(test.sum()),
        train_real=int(f.event[train].sum()),test_real=int(f.event[test].sum()),thresholds=limits,
        last_train_outcome=int(f.time_ns[train].max()+10*NS),first_test_decision=int(f.available_until[test].min()),
        decision_precedes_release_ns=int(NS),raw_workers=1)
    return pd.DataFrame(rows),pd.concat(scored,ignore_index=True),receipt


def run():
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    cache=OUT/"macro_prediction_inputs.parquet"
    f=build_prefix(pd.read_parquet(cache) if cache.exists() else None)
    f.to_parquet(cache,index=False)
    scores=[];forecasts=[];receipt={}
    for cohort in ["matched","two_clocks"]:
        quality,individual,receipt[cohort]=score_cohort(f,cohort)
        scores.append(quality);forecasts.append(individual)
    pd.concat(scores,ignore_index=True).to_csv(OUT/"macro_forecast_scores.csv",index=False)
    pd.concat(forecasts,ignore_index=True).to_parquet(OUT/"macro_forecasts.parquet",index=False)
    (OUT/"macro_forecast_receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):run()
