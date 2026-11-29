"""Exact same-entry deltas and capacity-constrained calendar-week accounts."""
import numpy as np
import pandas as pd
from experiments.poi_reversal_cost.report import account
from experiments.adaptive_poi_route.learn import daily_results
from .paths import OUT,BASE,ARMS


def choose(f,which,frac=False):
    arms=np.asarray(which)
    cash=f.close.to_numpy().copy()
    end=f.close_end.to_numpy().copy()
    for a in np.unique(arms):
        if a=="close":continue
        ix=arms==a
        cash[ix]=f.loc[ix,a]
        end[ix]=f.loc[ix,a+"_end"]
    if frac:
        cash=(cash+f.close.to_numpy())/2.
        end=np.where(np.isfinite(cash),np.maximum(end,f.close_end),-1)
    return f.assign(arm=arms,pnl=cash,end=end)


def summarize(f,dates):
    led=account(f)
    daily=daily_results(led,dates)
    dd=daily.reset_index()
    dd["week"]=pd.to_datetime(dd.day).dt.to_period("W-SUN").astype(str)
    weeks=dd.groupby("week").agg(days=("day","size"),good=("net","count"),cash=("net","sum"),trades=("attempts","sum"))
    weeks["cash"]=weeks.cash.where(weeks.good==weeks.days)
    p=weeks[(weeks.days>=3)&weeks.cash.notna()]
    risk=np.r_[0.,led.pnl.dropna().cumsum()]
    stats=dict(days=len(dd),known_days=dd.net.count(),unknown_trades=led.pnl.isna().sum(),orders=len(led),
        active=(dd.attempts>0).sum(),two=(dd.attempts>=2).sum(),total=dd.net.sum(min_count=len(dd)),
        known_total=dd.net.sum(),weeks=len(weeks),eligible_weeks=(weeks.days>=3).sum(),known_weeks=len(p),
        weekly_median=p.cash.median(),weekly_min=p.cash.min(),weekly_max=p.cash.max(),
        positive_weeks=(p.cash>0).sum(),positive_days=(dd.net>0).sum(),
        after_3_best=p.cash.sort_values().iloc[:-3].sum(),worst_day=dd.net.min(),
        dd_settled=(np.maximum.accumulate(risk)-risk).max())
    return stats,led,weeks


def run():
    f=pd.read_parquet(OUT/"paths.parquet")
    forecasts=pd.read_parquet(OUT/"predictions.parquet")
    dates=pd.read_csv(BASE.parent/"session_poi_profile/sessions.csv")
    entries=pd.read_parquet(BASE/"predictions.parquet").query("model=='geometry' and split=='train'")
    results=[];times=[];actions=[]
    for cap,gcap in f.groupby("cap"):
        for q in (.25,.75):
            cutoff=entries.prob.quantile(q)
            for split,g in gcap[gcap.prob>=cutoff].groupby("split"):
                sample=dates.loc[dates.split==split,"day"]
                g=g.sort_values(["signal","id"]).reset_index(drop=True)
                policies={name:choose(g,np.full(len(g),name)) for name in ARMS}
                eligible=(g.contact>=0)&g.distance.notna()&(g.gain>0)
                structural=eligible & (g.eff30>.25) & (g.move30>g.spread) & (g.distance>=g.gap)
                policies["momentum_gate"]=choose(g,np.where(structural,"next","close"))
                if split!="train":
                    for (variant,cadence),p in forecasts[(forecasts.cap==cap)&(forecasts.split==split)].groupby(["variant","cadence"]):
                        z=p.set_index("id").reindex(g.id)
                        nxt=z.pred_next.fillna(-np.inf).to_numpy()
                        trail=z.pred_trail.fillna(-np.inf).to_numpy()
                        act=np.where(np.maximum(nxt,trail)>0,np.where(nxt>=trail,"next","trail"),"close")
                        tag=variant+"_"+cadence
                        policies[tag]=choose(g,act)
                        if variant=="full":policies[tag+"_half"]=choose(g,act,frac=True)
                reference,ref_ledger,ref_weeks=summarize(policies["close"],sample)
                for name,p in policies.items():
                    stats,led,weeks=summarize(p,sample)
                    common=pd.concat([weeks.cash,ref_weeks.cash],axis=1,keys=["current","base"]).dropna()
                    common=common.loc[weeks.days.reindex(common.index)>=3]
                    same=p.set_index("id").loc[ref_ledger.id,"pnl"].to_numpy()-ref_ledger.pnl.to_numpy()
                    summary=dict(cap=cap,quantile=q,split=split,policy=name,**stats,paired_weeks=len(common),
                        paired_median_increment=(common.current-common.base).median(),
                        common_total_increment=(common.current-common.base).sum(),better_weeks=(common.current>common.base+1e-8).sum(),
                        same_known=np.isfinite(same).sum(),same_net_increment=np.nansum(same),
                        changed=(led.arm.ne("close")&led.contact.ge(0)&led.distance.notna()&(led.gain>0)).sum())
                    results.append(summary)
                    times.append(weeks.reset_index().assign(cap=cap,quantile=q,split=split,policy=name))
                    if split!="train" and q==.25 and cap==4 and name in ["close","next","full_daily","full_weekly","trail"]:
                        actions.append(led[["day","id","signal","contact","end","arm","pnl"]].assign(policy=name))
    pd.DataFrame(results).to_csv(OUT/"scores.csv",index=False)
    pd.concat(times).to_csv(OUT/"weeks.csv",index=False)
    pd.concat(actions).to_parquet(OUT/"selected.parquet",index=False)


if __name__=="__main__":run()
