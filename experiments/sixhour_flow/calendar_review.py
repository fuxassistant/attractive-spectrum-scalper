"""Separate available-date weeks, complete five-date weeks, and common replay support."""
import numpy as np
import pandas as pd
from .features import OUT
from .event_models import read
from .models import partition


def days_panel():
    f=read()
    f["split"]=f.date.map(partition)
    f["all_fixed_sides_known"]=f[["y_with_fixed_100_cash","y_against_fixed_100_cash"]].notna().all(axis=1)
    f["all_runner_sides_known"]=f[["y_with_runner_100_cash","y_against_runner_100_cash"]].notna().all(axis=1)
    d=f.groupby(["date","split"],as_index=False).agg(events=("uid","size"),
        complete_fixed=("all_fixed_sides_known","all"),complete_runner=("all_runner_sides_known","all"))
    d["week"]=pd.to_datetime(d.date).dt.to_period("W").astype(str).str[:10]
    return d


def review(daily,d,style,arm,mask_name):
    f=d.merge(daily[["date","net","unknown","attempts","known_trades"]],on="date",how="inner",validate="one_to_one")
    f["ok"]=~f.unknown
    if mask_name=="all_offered_supported":f["ok"]&=f["complete_runner" if arm=="runner" else "complete_fixed"]
    records=[];weekly=[]
    for split,g in f.groupby("split"):
        w=g.groupby("week").agg(dates=("date","size"),eligible_days=("ok","sum"),all_known=("ok","all"),
                net=("net","sum"),attempts=("attempts","sum"),fills=("known_trades","sum"))
        w.loc[~w.all_known,"net"]=np.nan
        w["calendar_5"]=(w.dates==5)
        for window,sel in (("observed",w.all_known),("five_dates",w.all_known&w.calendar_5)):
            x=w[sel];v=x.net.to_numpy()
            included_days=g[(g.week.isin(x.index))&g.ok]
            loo=[np.median(np.delete(v,i)) for i in range(len(v))] if len(v)>1 else [np.nan]
            records.append(dict(model=style,arm=arm,support=mask_name,split=split,window=window,
                         available_dates=len(g),available_weeks=len(w),eligible_days=int(g.ok.sum()),
                         unknown_execution=int(g.unknown.sum()),all_offered_missing=int((~g.complete_fixed).sum()),
                         calendar_5_weeks=int(w.calendar_5.sum()),known_weeks=len(x),represented_days=x.dates.sum(),
                         excluded_incomplete_calendar=len(w)-w.calendar_5.sum(),
                         all_attempts=g.attempts.sum(),all_fills=g.known_trades.sum(),known_day_net=g.loc[g.ok,"net"].sum(),
                         attempts=x.attempts.sum(),fills=x.fills.sum(),net=v.sum(),positive=(v>1e-8).sum(),
                         negative=(v<-1e-8).sum(),zero=(np.abs(v)<=1e-8).sum(),median=np.median(v) if len(v) else np.nan,
                         worst=np.min(v) if len(v) else np.nan,loo_min=np.min(loo),loo_max=np.max(loo),
                         count25=included_days.known_trades.quantile(.25),count50=included_days.known_trades.median(),
                         count75=included_days.known_trades.quantile(.75),
                         wait_net=0.,wait_median=0.,weeks_above_wait=(v>1e-8).sum(),weeks_below_wait=(v<-1e-8).sum()))
        weekly.append(w.reset_index().assign(model=style,arm=arm,support=mask_name,split=split,wait_net=0.))
    return records,weekly


def run():
    calendar=days_panel();calendar.to_csv(OUT/"calendar_days.csv",index=False)
    days=pd.read_parquet(OUT/"event_daily.parquet")
    chosen=days[(days.model=="full")&days.fit.isin(["frozen","day","week"])&(days.control=="forecast")&(days.lat==100)]
    banks=[(m+"_"+t,a,g) for (m,t,a),g in chosen.groupby(["model","fit","arm"])]
    risk=pd.read_parquet(OUT/"risk_stop_daily.parquet")
    banks.extend(("stop_"+m+"_"+a,"fixed",g) for (m,a),g in risk.groupby(["model","arm"]))
    legs=pd.read_parquet(OUT/"leg_daily.parquet")
    chosen=legs[(legs.fit=="week")&(legs.control=="forecast")]
    banks.extend(("leg_"+m,a,g) for (m,a),g in chosen.groupby(["model","arm"]))
    rows=[];weeks=[]
    for name,arm,g in banks:
        for mask in ("strategy_execution","all_offered_supported"):
            rr,ww=review(g,calendar,name,arm,mask);rows.extend(rr);weeks.extend(ww)
    pd.DataFrame(rows).to_csv(OUT/"calendar_accounts.csv",index=False)
    pd.concat(weeks).to_csv(OUT/"calendar_weeks.csv",index=False)


if __name__=="__main__":run()
