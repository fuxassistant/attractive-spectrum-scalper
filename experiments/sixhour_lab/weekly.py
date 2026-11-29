"""Walk forward on completed session accounts with equal weekly weights."""
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.poi_reversal_cost.build import OUT as PARENT
from experiments.poi_reversal_cost.report import summarize

OUT=PARENT.parent/"sixhour_lab"


def weeks(days):
    group=days.groupby(days.index.to_period("W-SUN").start_time)
    return group.sum().where(group.count().eq(group.size(),axis=0))


def winner(history,objective):
    complete=history.dropna(axis=1)
    scores=complete.median() if objective=="median" else complete.mean()
    if scores.empty or scores.max()<=0:
        return "WAIT"
    return scores.idxmax()


def choose(history,day,width,objective):
    monday=day.to_period("W-SUN").start_time
    h=history.loc[(history.index<monday)&(history.index>=monday-pd.Timedelta(weeks=width))]
    return winner(h,objective) if len(h)==width else "WAIT"


def accounts():
    p=pd.read_parquet(PARENT/"predictions.parquet").query("model=='geometry'")
    df=pd.read_parquet(PARENT/"contact_orders.parquet").query("radius==4").merge(
        p[["id","prob"]],on="id",validate="many_to_one")
    cal=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    days=sorted(cal.day)
    cash=pd.DataFrame(index=pd.to_datetime(days),data={"WAIT":0.})
    fills=pd.DataFrame(index=cash.index,data={"WAIT":0})
    for cutoff in (0.,.25,.50,.75):
        limit=p.loc[p.split=="train","prob"].quantile(cutoff) if cutoff else -1.
        for cap,g in df[df.prob>=limit].groupby("cap"):
            name=f"q{cutoff:g}_cap{cap:g}"
            _,_,d=summarize(g,days)
            cash[name]=d.net.to_numpy()
            fills[name]=d.attempts.to_numpy()
    return cash,fills


def scores(net,opens):
    w=weeks(net.to_frame()).iloc[:,0]
    totals=w.dropna()
    interior=w[(w.index>=net.index.min())&(w.index+pd.Timedelta(days=4)<=net.index.max())]
    val=net.dropna().to_numpy()
    curve=np.r_[0.,val.cumsum()]
    return dict(days=len(net),orders=opens.sum(),activity2=(opens>=2).sum(),known=net.count(),
        total=net.sum(min_count=len(net)),settled=net.sum(min_count=1),median_day=np.median(val) if len(val) else np.nan,
        win_days=(net>0).sum(),loss_days=(net<0).sum(),weeks=len(w),observed_weeks=len(totals),
        week_median=totals.median() if len(totals) else np.nan,week_mean=w.mean(),
        win_weeks=(w>0).sum(),lose_weeks=(w<0).sum(),flat_weeks=(w==0).sum(),interior_weeks=interior.count(),
        interior_median=interior.dropna().median() if interior.notna().any() else np.nan,
        worst_week=w.min(),worst_day=net.min(),drawdown_known=max(np.maximum.accumulate(curve)-curve) if len(val) else np.nan)


def run():
    OUT.mkdir(exist_ok=True)
    cash,fills=accounts()
    weekly=weeks(cash)
    selected={}
    for objective in ("mean","median"):
        for width in (4,12):
            for clock in ("weekly","daily","frozen"):
                seq=[]
                for i,dt in enumerate(cash.index):
                    if clock=="daily":
                        hist=cash.iloc[max(0,i-width*5):i]
                        if len(hist)==width*5:
                            groups=hist.groupby(np.arange(len(hist))//5)
                            name=winner(groups.sum().where(groups.count()==5),objective)
                        else:
                            name="WAIT"
                    else:
                        limit=pd.Timestamp("2026-04-01") if clock=="frozen" else dt
                        name=choose(weekly,limit,width,objective) if dt>=limit or clock=="weekly" else "WAIT"
                    seq.append(name)
                selected[f"{clock}_{width}_{objective}"]=seq
    choices=pd.DataFrame(selected,index=cash.index)
    choices.to_csv(OUT/"choices.csv",index_label="day")
    for key,seq in selected.items():
        cash[key]=[cash.loc[dt,arm] for dt,arm in zip(cash.index,seq)]
        fills[key]=[fills.loc[dt,arm] for dt,arm in zip(fills.index,seq)]
    cash.to_csv(OUT/"daily.csv",index_label="day")
    fills.to_csv(OUT/"opens.csv",index_label="day")
    results=[]
    blocks=[("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),("post_train","2026-04-01","2026-09-01")]
    for split,begin,end in blocks:
        for name in cash:
            results.append(dict(split=split,policy=name,**scores(cash.loc[begin:end,name],fills.loc[begin:end,name])))
    pd.DataFrame(results).to_csv(OUT/"weekly_scores.csv",index=False)


if __name__=="__main__":
    run()
