"""Partial-identification bounds for a calendar weekly median with missing payouts."""
import numpy as np
import pandas as pd
from .weekly import OUT


def bounds(known):
    v=np.asarray(known,dtype=float)
    def midpoint(x):
        s=np.sort(x)
        return (s[(len(s)-1)//2]+s[len(s)//2])/2
    return midpoint(np.where(np.isnan(v),-np.inf,v)),midpoint(np.where(np.isnan(v),np.inf,v))


def cover(series,start,end):
    calendar=pd.date_range(start,end,freq="B")
    s=series.loc[start:end].sort_index()
    s.index=pd.DatetimeIndex(s.index).normalize()
    period=s.index.to_period("W-SUN")
    a=s.groupby(period).agg(["sum","count","size"])
    w=calendar.to_period("W-SUN")
    expected=pd.Series(1,index=calendar).groupby(w).sum()
    a=a.reindex(expected.index)
    sum_known=a["sum"].where((a["count"]==a["size"])&(a["size"]>0))
    exact_week=sum_known.where(a["size"]==expected)
    stats={}
    for rule,x in (("recorded_dates",sum_known[a["size"]>0]),("all_weeks",sum_known),("all_weekdays",exact_week)):
        if x.empty:continue
        lo,hi=bounds(x)
        stats[rule]=dict(weeks=len(x),known=x.count(),observed_median=x.median(),median_lower=lo,median_upper=hi,
            guaranteed_green=(x>0).sum(),guaranteed_red=(x<0).sum(),unknown=x.isna().sum(),
            captured_days=len(s),announced_weekdays=len(calendar),missing_weekdays=len(calendar)-len(s))
    return stats


def run():
    calendar=pd.read_csv(OUT/"daily.csv",index_col="day",parse_dates=True)
    collected=[]
    for split,a,b in (("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01")):
        for name in ("q0.25_capinf","q0.25_cap4","q0.75_cap4","daily_12_median"):
            for rule,v in cover(calendar[name],a,b).items():collected.append(dict(split=split,policy=name,rule=rule,**v))
    if (OUT/"budget_daily.csv").exists():
        f=pd.read_csv(OUT/"budget_daily.csv",parse_dates=["day"])
        for policy,g in f.groupby("policy"):
            for rule,v in cover(g.set_index("day").net,"2026-09-02","2026-09-25").items():
                collected.append(dict(split="sep",policy=policy,rule=rule,**v))
    pd.DataFrame(collected).to_csv(OUT/"weekly_coverage_bounds.csv",index=False)


if __name__=="__main__":run()
