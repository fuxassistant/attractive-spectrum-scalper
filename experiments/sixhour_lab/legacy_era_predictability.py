"""Is next week's net-positive, sufficiently active regime forecastable before it starts?"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .legacy import RESULT
from .legacy_gc import upstream


SAVE=RESULT/"regime_forecast"
MKT=["m3_abs","m3_range","eff","up_share","overlap_move"]
RECENT=["win","cash_unit","attempts","multi","week_cash","week_green","week_roll"]


def build():
    data=upstream("delayedfeed_seed31_oneway0.225")
    t=np.asarray(data.time)
    keep=(t>=pd.Timestamp("2017-01-01").value//1000000)&(data.phase>0)
    ii=np.flatnonzero(keep)
    change=data.close[ii]-data.close[ii-1]
    change[t[ii]-t[ii-1]!=180000]=np.nan
    date=pd.to_datetime(t[ii],unit="ms").normalize()
    q=pd.DataFrame(dict(price=data.close[ii],absolute=np.abs(change),up=np.where(np.isfinite(change),change>0,np.nan),
                        overlap=np.where(data.phase[ii]==2,np.abs(change),np.nan)),index=date)
    p=q.groupby(level=0).agg(m3_abs=("absolute","median"),hi=("price","max"),lo=("price","min"),
          first=("price","first"),last=("price","last"),travel=("absolute","sum"),up_share=("up","mean"),
          overlap_move=("overlap","median"),ticks=("price","count"))
    p["m3_range"]=p.hi-p.lo
    p["eff"]=(p["last"]-p["first"])/p.travel.replace(0,np.nan)
    p.loc[p.ticks<30,MKT]=np.nan
    frames=[]
    origins=(("2019","early2019_delayedfeed_seed31_oneway0.225"),
             ("2022","early2022_delayedfeed_seed31_oneway0.225"),("2025","delayedfeed_seed31_oneway0.225"))
    for origin,folder in origins:
        for tag,early,late in (("gate","rt045_margin1","all_1"),("unrestricted","rt045_parent","parent")):
            if origin=="2025":
                raw=pd.read_parquet(RESULT/folder/"turnover_days.parquet")
                d=raw[(raw.arm==late)&(raw.fee==.225)][["day","pnl","entries"]].rename(columns={"pnl":"net"})
                contract=pd.read_csv(RESULT/folder/"weekly_results.csv")
                full=set(pd.to_datetime(contract.loc[(contract.policy=="enriched_adaptive")&contract.full_calendar_week,"week"]))
            else:
                raw=pd.read_csv(RESULT/folder/"daily.csv")
                d=raw[raw.policy==early][["day","net","entries"]].copy()
                full=None
            d["day"]=pd.to_datetime(d.day)
            d=d.set_index("day").sort_index()
            d["week"]=d.index.to_period("W").start_time
            d["origin"]=origin
            d["rule"]=tag
            d["full"]=True if full is None else d.week.isin(full)
            frames.append(d)
    daily=pd.concat(frames)
    rows=[]
    for tag,g in daily.groupby("rule"):
        g=g.sort_index().copy()
        assert g.index.is_unique
        # Target histories from an earlier WFV origin are observable. Also carry a mask marking the week of restart.
        g["win"]=g.net>0
        g["multi"]=g.entries>=2
        for week,v in g.groupby("week"):
            if not v.full.all():
                continue
            prior=g.loc[g.index<week].tail(20)
            px=p.loc[p.index<week].dropna(subset=["m3_abs"]).tail(20)
            if len(prior)<20 or len(px)<20:
                continue
            old_weeks=g[(g.index<week)&g.full].groupby("week").net.sum().tail(8)
            if len(old_weeks)<4:
                continue
            recent_vol=max(1e-6,px.m3_abs.median())
            rec=dict(week=week,origin=v.origin.iat[0],rule=tag,net=v.net.sum(),positive=int(v.net.sum()>0),
                activity=int(v.multi.mean()>=.5),active_green=int(v.net.sum()>0 and v.multi.mean()>=.5),
                days=len(v),multi_days=v.multi.sum(),entries=v.entries.sum(),old_last_day=prior.index.max(),
                market_last_day=px.index.max(),win=prior.win.mean(),cash_unit=prior.net.median()/recent_vol,
                attempts=prior.entries.mean(),multi=prior.multi.mean(),
                week_cash=np.median(old_weeks)/recent_vol,week_green=(old_weeks>0).mean(),
                week_roll=old_weeks.iat[-1]/recent_vol)
            rec.update({k:px[k].median() for k in MKT})
            rows.append(rec)
    x=pd.DataFrame(rows).sort_values(["rule","week"])
    assert (x.old_last_day<x.week).all() and (x.market_last_day<x.week).all()
    return x


def evaluate():
    SAVE.mkdir(exist_ok=True)
    x=build()
    x.to_parquet(SAVE/"weekly_states.parquet",index=False)
    result=[]
    for tag,z in x.groupby("rule"):
        z=z.sort_values("week").reset_index(drop=True)
        for i in range(52,len(z)):
            g=z.iloc[max(0,i-104):i]
            now=z.iloc[i:i+1]
            for target in ("positive","activity","active_green"):
                y=g[target].to_numpy()
                mean=(1+y.sum())/(len(y)+2)
                for name,cols in (("trailing_base",[]),("market",MKT),("shadow",RECENT),("both",MKT+RECENT)):
                    pred=mean
                    if cols and np.unique(y).size==2:
                        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=150,random_state=8259))
                        med=g[cols].median().fillna(0.)
                        train=g[cols].fillna(med)
                        current=now[cols].fillna(med)
                        # Clip by the training support; later dollar amplitudes are visibly outside it.
                        low,hi=train.quantile(.02),train.quantile(.98)
                        model.fit(train.clip(low,hi,axis=1),y)
                        pred=model.predict_proba(current.clip(low,hi,axis=1))[0,1]
                    result.append(dict(rule=tag,week=now.week.iat[0],origin=now.origin.iat[0],method=name,
                        target=target,prob=pred,actual=now[target].iat[0],latest_training_week=g.week.max(),
                        net=now.net.iat[0],entries=now.entries.iat[0],prior_m3=now.m3_abs.iat[0],
                        market_above_prior_range=int(now.m3_abs.iat[0]>g.m3_abs.quantile(.95))))
    out=pd.DataFrame(result)
    assert (out.latest_training_week<out.week).all()
    out.to_parquet(SAVE/"predictions.parquet",index=False)
    summary=[]
    for keys,f in out.groupby(["rule","origin","target","method"]):
        base=out[(out.rule==keys[0])&(out.origin==keys[1])&(out.target==keys[2])&(out.method=="trailing_base")]
        base=base.set_index("week").reindex(f.week)
        loss=(f.prob.to_numpy()-f.actual.to_numpy())**2
        gain=(base.prob.to_numpy()-f.actual.to_numpy())**2-loss
        rng=np.random.default_rng(66721)
        idx=(rng.integers(0,len(gain)-3,size=(2048,(len(gain)+3)//4,1))+np.arange(4)).reshape(2048,-1)[:,:len(gain)]
        lo,hi=np.quantile(gain[idx].mean(1),[.025,.975])
        summary.append(dict(rule=keys[0],origin=keys[1],target=keys[2],method=keys[3],weeks=len(f),
            wins=f.actual.sum(),frequency=f.actual.mean(),brier=loss.mean(),increment=gain.mean(),lo=lo,hi=hi,
            auc=roc_auc_score(f.actual,f.prob) if f.actual.nunique()==2 else np.nan,
            favorable=f.prob.ge(.55).sum(),actual_if_favorable=f.loc[f.prob>=.55,"actual"].mean(),
            mean_assumed=f.prob.mean(),prior_m3_median=f.prior_m3.median(),above_support=f.market_above_prior_range.sum()))
    pd.DataFrame(summary).to_csv(SAVE/"scores.csv",index=False)
    groups=[]
    for (origin,tag),f in x.groupby(["origin","rule"]):
        groups.append(dict(origin=origin,rule=tag,full_weeks=len(f),two_on_most_days=f.activity.sum(),
                           active_green=f.active_green.sum(),median_cash=f.net.median(),total=f.net.sum(),
                           prior_m3_usd=f.m3_abs.median(),past_day_range=f.m3_range.median(),median_weekly_orders=f.entries.median()))
    pd.DataFrame(groups).to_csv(SAVE/"weekly_baselines.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        evaluate()
