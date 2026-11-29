"""Executable one-position accounts and event-level calibration at mature decisions."""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .dataset import OUT, RES


def select_account(frame, dates, arm="4"):
    cash, end = "pnl"+arm, "end"+arm
    picks = []
    free = -1
    prev = None
    for row in frame.sort_values(["day","signal","id"],kind="stable").itertuples():
        if prev != row.day:
            free = -1
            prev = row.day
        if row.signal < free:
            continue
        p = getattr(row,cash)
        free = int(getattr(row,end)) if np.isfinite(p) else np.iinfo(np.int64).max
        picks.append((row.day, row.id, row.signal, float(p)))
    ledger = pd.DataFrame(picks,columns=["day","id","signal","cash"])
    daily = pd.DataFrame(index=pd.Index(sorted(set(dates)),name="day"))
    grouped = ledger.groupby("day").cash
    daily["orders"] = grouped.size().reindex(daily.index,fill_value=0)
    known = grouped.count().reindex(daily.index,fill_value=0)
    daily["known"] = known
    daily["cash"] = grouped.sum().reindex(daily.index,fill_value=0).where(known==daily.orders)
    return ledger,daily


def weekly_view(daily):
    dt = pd.to_datetime(daily.index)
    periods = dt.to_period("W-SUN")
    g = daily.groupby(periods)
    w = pd.DataFrame(dict(cash=g.cash.sum(),orders=g.orders.sum(),days=g.size()))
    w["cash"] = w.cash.where(g.cash.count()==w.days)
    monday = w.index.start_time
    w["inside_calendar"] = (monday >= dt.min()) & (monday+pd.Timedelta(days=4)<=dt.max())
    # Strict stability metric uses five actually observed weekdays. Short holidays
    # remain in the observed-calendar sensitivity without pretending to be complete.
    w["full_calendar"] = w.inside_calendar & w.days.eq(5)
    return w


def summarize(frame,dates,arm):
    ledger,daily=select_account(frame,dates,arm)
    w=weekly_view(daily)
    strict=w.loc[w.full_calendar,"cash"]
    known=ledger.cash.dropna().astype(float)
    curve=np.r_[0.,known.cumsum()]
    valid=daily.cash.dropna()
    return dict(proposed=len(frame),orders=len(ledger),days=len(daily),active_days=(daily.orders>0).sum(),
                multi_days=(daily.orders>=2).sum(),three_days=(daily.orders>=3).sum(),
                unknown=len(ledger)-len(known),settled_days=len(valid),known_sum=valid.sum(),
                full_sum=valid.sum() if len(valid)==len(daily) else np.nan,median_day=valid.median(),
                day_pos=(valid>1e-8).sum(),weeks=len(w),full_weeks=len(strict),
                settled_full_weeks=strict.count(),week_pos=(strict>1e-8).sum(),
                median_week=strict.median(),median_observed_week=w.loc[w.inside_calendar,"cash"].median(),
                min_week=strict.min(),worst_trade=known.min(),
                close_dd=(np.maximum.accumulate(curve)-curve).max()),daily,w


def signals_quality(pred,train):
    out=[]
    for target,truth,train_truth in [
            ("returned",pred.ret,train.ret),
            ("profit4",(pred.pnl4>0).where(pred.pnl4.notna()),(train.pnl4>0).where(train.pnl4.notna())),
            ("loss8",(pred.pnl_inf< -8).where(pred.pnl_inf.notna()),(train.pnl_inf< -8).where(train.pnl_inf.notna()))]:
        y=truth.astype(float)
        prob=pred[target]
        ok=y.notna()
        y=y[ok]; prob=prob[ok]
        brier=((y-prob)**2).mean()
        ref=((y-float(train_truth.mean()))**2).mean()
        out.append(dict(target=target,n=len(y),rate=y.mean(),forecast=prob.mean(),brier=brier,
                        constant_brier=ref,brier_gain=ref-brier,
                        auc=roc_auc_score(y,prob) if y.nunique()>1 else np.nan,
                        low_quartile=y[prob<=prob.quantile(.25)].mean(),high_quartile=y[prob>=prob.quantile(.75)].mean()))
    return out


def evaluate_files(files,frame,calendar,dest,ref_train):
    accounts=[];quality=[];daily_rows=[];weekly_rows=[]
    for path in files:
        scored=pd.read_parquet(path).merge(frame,on=["id","day","signal","n","split"],validate="many_to_one")
        for (mode,strategy,split),population in scored.groupby(["mode","strategy","split"]):
            dates=calendar.loc[calendar.split.eq(split),"day"]
            for scope in ["first","all"]:
                g=population[population.n.eq(1)] if scope=="first" else population
                train=ref_train[ref_train.n.eq(1)] if scope=="first" else ref_train
                keys=dict(mode=mode,strategy=strategy,split=split,scope=scope)
                quality.extend(dict(**keys,**r) for r in signals_quality(g,train))
                for arm in ["4","_inf"]:
                    cuts={"unfiltered":np.ones(len(g),bool),"wait":np.zeros(len(g),bool)}
                    names=["returned","profit4","cap4","decomposed"] if arm=="4" else ["returned","uncapped"]
                    for score in names:
                        for percent in [25,75]:
                            cuts[score+"_q"+str(percent)] = g[score]>=g[f"{scope}_{score}_q{percent}"]
                    for name,pick in cuts.items():
                        stat,daily,week=summarize(g[pick],dates,arm)
                        context=dict(**keys,arm=arm,gate=name)
                        accounts.append(dict(**context,**stat))
                        if name in ("unfiltered","returned_q25","returned_q75","cap4_q25","cap4_q75"):
                            daily_rows.append(daily.reset_index().assign(**context))
                            weekly_rows.append(week.rename_axis("week").reset_index().assign(**context))
    pd.DataFrame(accounts).to_csv(OUT/(dest+"_accounts.csv"),index=False)
    pd.DataFrame(quality).to_csv(OUT/(dest+"_quality.csv"),index=False)
    pd.concat(daily_rows,ignore_index=True).to_csv(OUT/(dest+"_daily.csv"),index=False)
    pd.concat(weekly_rows,ignore_index=True).to_csv(OUT/(dest+"_weekly.csv"),index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--modes",nargs="+",default=["geometry","snapshot","set","gru"])
    args=parser.parse_args()
    rows=pd.read_parquet(OUT/"rows.parquet")
    cal=pd.read_csv(RES/"session_poi_profile/sessions.csv")
    evaluate_files([OUT/(m+"_predictions.parquet") for m in args.modes],rows,cal,"historical",rows[rows.split=="train"])
