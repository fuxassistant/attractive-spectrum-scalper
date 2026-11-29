"""Summaries of physical returns, executable account tails, and frozen decision models."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.adaptive_poi_route.learn import daily_results,week_interval
from experiments.landmark_level_routes.paths import LAT
from experiments.session_poi_profile.study import ridge
from .build import OUT,PARENT


def account(g):
    picks=[]
    last_day=None
    free=-1
    slots=g[["day","signal","id","end","pnl"]].sort_values(["day","signal","id"])
    for r in slots.itertuples():
        if r.day!=last_day:
            free=-1
            last_day=r.day
        if r.signal>=free:
            picks.append(r.Index)
            free=int(r.end) if np.isfinite(r.pnl) else np.iinfo(np.int64).max
    return g.loc[picks]


def summarize(g,dates):
    led=account(g)
    daily=daily_results(led,dates)
    cash=daily.net.dropna()
    lo,hi,_=week_interval(cash)
    trades=led.pnl.dropna()
    curve=np.r_[0.,trades.cumsum()]
    return dict(proposed=len(g),orders=len(led),active=led.day.nunique(),complete=len(cash),
        full=cash.sum(min_count=len(dates)),known=cash.sum(),unknown=led.pnl.isna().sum(),low=lo,high=hi,
        positive=(trades>0).sum(),worst=trades.min(),worst_day=cash.min(),best_day=cash.max(),
        es5=trades.nsmallest(max(1,int(np.ceil(len(trades)*.05)))).mean(),
        settled_drawdown=np.max(np.maximum.accumulate(curve)-curve),
        no_best3=cash.sort_values().iloc[:-3].sum()),led,daily


def apply_arm(g,arm):
    return g.assign(pnl=g[arm],end=g[arm+"_end"])


def describe_risk(r,c,dates):
    rows=[]
    for (split,bank,status),g in r.groupby(["split","bank","status"]):
        row=dict(split=split,bank=bank,status=status,episodes=len(g))
        for field in ["mae","mark","wait_min","max_on_return"]:
            series=g[field].dropna()
            row[field+"_n"]=len(series)
            for name,value in [("mean",series.mean()),("median",series.median()),("p90",series.quantile(.90)),
                               ("p95",series.quantile(.95)),("p99",series.quantile(.99)),("max",series.max()),("min",series.min())]:
                row[field+"_"+name]=value
        for n in [2,4,8]:
            vals=g["beyond"+str(n)]
            row["beyond"+str(n)]=vals.sum()
            row["known"+str(n)]=vals.count()
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"risk_groups.csv",index=False)
    scores=[];components=[];daily_rows=[]
    for (split,cap),g in c.groupby(["split","cap"]):
        stat,led,daily=summarize(g,dates[split])
        scores.append(dict(split=split,cap=cap,**stat))
        daily_rows.append(daily.reset_index().assign(split=split,cap=cap))
        for status,p in led.groupby("eventual"):
            components.append(dict(split=split,cap=cap,eventual=status,n=len(p),known=p.pnl.count(),
                mean=p.pnl.mean(),cash=p.pnl.sum(),win=(p.pnl>0).sum(),takes=p.status.eq("TAKE").sum(),
                stops=p.status.eq("STOP").sum(),clock=p.status.eq("TIME").sum(),min=p.pnl.min()))
    pd.DataFrame(scores).to_csv(OUT/"risk_caps.csv",index=False)
    pd.concat(daily_rows).to_csv(OUT/"cap_daily.csv",index=False)
    pd.DataFrame(components).to_csv(OUT/"cap_components.csv",index=False)


def attach_stall_exit(f):
    keys=["id","radius"]
    later=f[f["mode"]=="stall"][keys+["signal","liquidation"]].rename(
        columns={"signal":"stall_time","liquidation":"stall_px"})
    later["stall_time"]=later.stall_time.astype("Int64")
    f=f.merge(later,on=keys,how="left",validate="many_to_one")
    use=f["mode"].eq("turn1") & f.stall_time.notna() & (f.stall_time>f.signal) & (
        (f.trail_trigger<0) | (f.stall_time<f.trail_trigger))
    f["exit_stall"]=f.trail.where(~use,f.side*(f.stall_px-f.buy_or_sell))
    f["exit_stall_end"]=f.trail_end.where(~use,(f.stall_time.fillna(-1)+LAT).astype("int64"))
    return f


def geometries(f,dates):
    f=f.assign(half=(f.lip+f.trail)/2,half_end=f.trail_end)
    rows=[];accounts=[]; daily_rows=[]
    for (bank,split,radius,mode),g in f.groupby(["bank","split","radius","mode"]):
        groups={"all":g}
        if mode=="turn2":
            fast=(g.seconds<=30)&(g.eff>=2/3)
            groups.update(fast=g[fast],other=g[~fast])
        for state,p in groups.items():
            base=dict(bank=bank,split=split,radius=radius,mode=mode,state=state)
            rows.append(dict(**base,signals=len(p),known=p.returns.count(),returns=p.returns.sum(),
                return_rate=p.returns.mean(),target_first=p.lip_take.mean(),distance=p.remain.median(),
                depth=p.peak.median(),spread=p.spread.median(),per_day=len(p)/len(dates[split])))
            for arm in ["lip","half","trail","common","average","pyramid"]+(["exit_stall"] if mode=="turn1" else []):
                st,led,daily=summarize(apply_arm(p,arm),dates[split])
                accounts.append(dict(**base,arm=arm,adds=(led[arm+"_legs"]>1).sum() if arm in ("average","pyramid") else 0,
                    third=(led[arm+"_legs"]==3).sum() if arm in ("average","pyramid") else 0,**st))
                if bank=="clock" and radius in (4,8):
                    daily_rows.append(daily.reset_index().assign(**base,arm=arm))
    pd.DataFrame(rows).to_csv(OUT/"landmarks.csv",index=False)
    pd.DataFrame(accounts).to_csv(OUT/"landmark_accounts.csv",index=False)
    pd.concat(daily_rows).to_csv(OUT/"landmark_daily.csv",index=False)


def learn(f,dates):
    g=f[(f.radius==4)&(f["mode"]=="turn2")&(f.bank=="clock")].copy().reset_index(drop=True)
    tr=g.split=="train"
    coords=["remain","minutes","side","kind","clock"]
    path=["seconds","eff","peak","prior_visits","range30","drift30","flips","spread","spread_change"]
    metrics=[];results=[];decisions=[]
    for name,cols in [("geometry",coords),("path",coords+path)]:
        pred=ridge(g[cols],g.returns,tr).clip(0,1)
        q1=ridge(g[cols],g.lip,tr)
        q2=ridge(g[cols],g.trail,tr)
        constant=g.loc[tr,"returns"].mean()
        threshold=np.quantile(pred[tr],.75)
        for split,p in g.groupby("split"):
            idx=p.index
            valid=p.returns.notna()
            y=p.loc[valid,"returns"]; fitted=pred[y.index]
            brier=np.square(y-fitted).mean()
            metrics.append(dict(model=name,split=split,n=len(y),brier=brier,constant=np.square(y-constant).mean(),
                corr=y.corr(pd.Series(fitted,index=y.index),method="spearman")))
            plans={"high_probability_lip":(pred[idx]>=threshold,np.full(len(p),"lip")),
                   "positive_lip":(q1[idx]>0,np.full(len(p),"lip")),
                   "positive_best":(np.maximum(q1[idx],q2[idx])>0,np.where(q1[idx]>=q2[idx],"lip","trail"))}
            for policy,(take,choice) in plans.items():
                frame=p.copy()
                frame["pnl"]=np.where(choice=="lip",p.lip,p.trail)
                frame["end"]=np.where(choice=="lip",p.lip_end,p.trail_end)
                st,_,_=summarize(frame[take],dates[split])
                results.append(dict(model=name,split=split,policy=policy,
                     return_rate=frame.loc[take,"returns"].mean(),**st))
            decisions.append(pd.DataFrame(dict(id=p.id,day=p.day,split=split,model=name,prob=pred[idx],
                realized=p.returns,expected_lip=q1[idx],expected_trail=q2[idx])))
    pd.DataFrame(metrics).to_csv(OUT/"model_metrics.csv",index=False)
    pd.DataFrame(results).to_csv(OUT/"model_accounts.csv",index=False)
    pd.concat(decisions).to_parquet(OUT/"predictions.parquet",index=False)


def run():
    calendar=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    dates={split:p.day for split,p in calendar.groupby("split")}
    risk=pd.read_parquet(OUT/"risk.parquet")
    caps=pd.read_parquet(OUT/"caps.parquet")
    f=attach_stall_exit(pd.read_parquet(OUT/"signals.parquet"))
    describe_risk(risk,caps,dates)
    geometries(f,dates)
    learn(f,dates)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
