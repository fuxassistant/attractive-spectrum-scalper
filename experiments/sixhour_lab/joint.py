"""Count simultaneously active and profitable dates and weeks."""
from pathlib import Path
import numpy as np
import pandas as pd
from .weekly import OUT

PERIODS=(("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-25"))


def describe(frame):
    h=frame.sort_index()
    groups=h.groupby(h.index.to_period("W-SUN"))
    stats=groups.net.agg(["sum","count","size"])
    stats["two_days"]=h.orders.ge(2).groupby(h.index.to_period("W-SUN")).sum()
    stats["net"]=stats["sum"].where(stats["size"]==stats["count"])
    stats["active"]=stats.two_days>=np.ceil(stats["size"]/2)
    active=(h.orders>=2)&h.net.notna()
    rows=[]
    for tag,minimum in (("all_recorded",1),("at_least_four_dates",4)):
        keep=stats[stats["size"]>=minimum]
        mask=keep.net.notna()&keep.active
        rows.append(dict(coverage=tag,total_weeks=len(keep),known_weeks=keep.net.count(),
            two_on_half_weeks=mask.sum(),green_and_active=((keep.net>0)&mask).sum(),
            green_weeks=(keep.net>0).sum(),flat_weeks=(keep.net==0).sum(),
            active_week_median=keep.loc[mask,"net"].median(),observed_week_median=keep.net.median(),
            n_days=len(h),known_days=h.net.count(),two_and_green=((h.net>0)&active).sum(),
            two_known_days=active.sum(),green_days=(h.net>0).sum(),n_entries=h.orders.sum(),
            days_five_or_more=(h.orders>=5).sum(),net_wo_best3=h.net.dropna().sort_values().iloc[:-3].sum(),
            worst_known_day=h.net.min()))
    return rows


def run():
    datasets={}
    daily=pd.read_csv(OUT/"daily.csv",parse_dates=["day"]).set_index("day")
    n=pd.read_csv(OUT/"opens.csv",parse_dates=["day"]).set_index("day")
    for key in ("q0.75_cap4","q0.25_cap4","q0.25_capinf","weekly_4_median","daily_12_median"):
        datasets["historical_"+key]=pd.DataFrame(dict(net=daily[key],orders=n[key]))
    g=pd.read_csv(OUT/"budget_daily.csv",parse_dates=["day"])
    for k,p in g.groupby("policy"):
        datasets["budget_"+k]=p.set_index("day")[["net","orders"]]
    if (OUT/"wait_daily.parquet").exists():
        g=pd.read_parquet(OUT/"wait_daily.parquet").query("rich and step==1 and cap=='tight' and clock=='weekly'")
        for k,p in g.groupby("policy"):
            datasets["brick_"+k]=p.set_index("day")[["net","attempts"]].rename(columns={"attempts":"orders"})
    if (OUT/"size_days.parquet").exists():
        g=pd.read_parquet(OUT/"size_days.parquet").query("variant=='fixed8'")
        for k,p in g.groupby("policy"):
            datasets["size_"+k]=p.set_index("day")[["net","attempts"]].rename(columns={"attempts":"orders"})
    rows=[]
    for key,p in datasets.items():
        for split,a,b in PERIODS:
            part=p.loc[a:b]
            if part.empty:continue
            rows.extend([dict(policy=key,split=split,**r) for r in describe(part)])
    pd.DataFrame(rows).to_csv(OUT/"joint_activity_week.csv",index=False)


if __name__=="__main__":run()
