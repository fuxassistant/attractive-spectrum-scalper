"""Sharp median bounds from incomplete weeks, without guessing a gain or loss for any missing fill."""
from pathlib import Path

import numpy as np
import pandas as pd

from .source import OUT


def order_bound(observed,total):
    x=np.asarray(observed,dtype=float);x=x[np.isfinite(x)]
    missing=total-len(x)
    if total<=0:return dict(weeks=0,known=0,unknown=0,positive_known=0,low=np.nan,high=np.nan,positive_low=np.nan,positive_high=np.nan)
    assert missing>=0
    lower=np.median(np.r_[np.full(missing,-np.inf),x])
    upper=np.median(np.r_[np.full(missing,np.inf),x])
    pos=(x>0).sum()
    return dict(weeks=total,known=len(x),unknown=missing,positive_known=pos,low=lower,high=upper,
                positive_low=pos/total,positive_high=(pos+missing)/total)


def calculate(folder,keys,weekly="weekly.csv",daily="daily.csv",output="week_median_bounds.csv"):
    wk=pd.read_csv(folder/weekly)
    dy=pd.read_csv(folder/daily)
    result=[]
    for group,g in wk.groupby(keys,dropna=False):
        tags=dict(zip(keys,group if isinstance(group,tuple) else (group,)))
        days=dy
        for field,val in tags.items():days=days[days[field].eq(val)]
        first,last=pd.Timestamp(days.day.min()),pd.Timestamp(days.day.max())
        monday=first if first.weekday()==0 else first+pd.offsets.Week(weekday=0)
        full=pd.date_range(monday,last-pd.Timedelta(days=4),freq="W-MON").strftime("%Y-%m-%d")
        five=g[g.days.eq(5)&g.week.isin(full)]
        result.append(dict(**tags,universe="observed_date_weeks",**order_bound(g.net,len(g))))
        result.append(dict(**tags,universe="all_intervening_five_weekdays",**order_bound(five.net,len(full))))
    pd.DataFrame(result).to_csv(folder/output,index=False)


if __name__=="__main__":
    for folder,keys in [
            (OUT/"results",["bank","cap","gap","policy"]),
            (OUT/"spot/dom_study",["bank","cap","policy","fee_per_roundtrip"]),
            (OUT/"spot/dom_strict",["bank","cap","policy","fee_per_roundtrip"]),
            (OUT/"scaled_gc",["period","bank","scale","policy_stop","plan"]),
            (OUT/"scaled_gc/risk_memory",["period","scale","frequency","style"]),
            (OUT/"scaled_gc/m1_teacher",["period","model","rule"])]:
        if (folder/"daily.csv").exists():calculate(folder,keys)
