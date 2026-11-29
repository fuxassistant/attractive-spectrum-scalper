"""Independent multi-year Shanghai level check with observable spot M1 closes."""
from collections import defaultdict
import numpy as np
import pandas as pd

from experiments.amplitude_trailing_v1.spot_bars import SOURCE, years
from experiments.landmark_regimes.earlier_gc import SGE_CLOSED
from experiments.landmark_regimes.events import week_interval
from .atlas_stats import rank_interval
from .build import OUT,week_of
from scipy.stats import spearmanr


def year_rows(yr,bars):
    ts=bars.timestamp_ms.to_numpy()//60_000
    first=ts[0]//1440*1440
    values=np.full((int(ts[-1]-first+1),4),np.nan)
    values[ts-first]=bars[["open","high","low","close"]].to_numpy()
    step=max(.1,np.floor(bars.open.iat[0]/1000+.5)*.1)
    history=defaultdict(list)
    labels=[]
    for d in pd.date_range(f"{yr}-01-01",f"{yr}-12-31",freq="B"):
        if d in SGE_CLOSED:
            continue
        day=d.strftime("%Y-%m-%d")
        week=week_of(day)
        old=(pd.Timestamp(week)-pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        midnight=d.tz_localize("UTC").value//60_000_000_000-first
        for clock,stamp,end in (("SGE_open",60,135),("SGE_AM",135,375)):
            t=midnight+stamp
            if t<0 or t+5>=len(values):
                continue
            hist=values[t:t+5]
            if not np.isfinite(hist).all():
                continue
            for px in (hist[:,1].max(),hist[:,2].min()):
                history[int(np.floor(px/step+.5))].append(day)
            if midnight+end>len(values):
                continue
            path=values[t+5:midnight+end,3]
            if not len(path) or not np.isfinite(path).all():
                continue
            mid=hist[-1,3]/step
            for center in range(int(np.ceil(mid-24)),int(np.floor(mid+24))+1):
                if abs(mid-center)<4:
                    continue
                eligible=[dt for dt in history.get(center,[]) if dt>=old]
                side=1 if center>mid else -1
                z=side*(path/step-center)
                first_near=np.flatnonzero(z>=-1-1e-9)
                touched=0
                bounced=np.nan
                if len(first_near):
                    i=first_near[0]
                    if z[i]>1+1e-9:
                        touched=np.nan
                    else:
                        touched=1
                        result=np.flatnonzero(abs(z[i:])>=4-1e-9)+i
                        if len(result):
                            bounced=float(z[result[0]]<0)
                labels.append((yr,day,week,clock,center,side,len(eligible),any(dt<week for dt in eligible),
                               any(dt>=week for dt in eligible),touched,bounced,step))
    return labels


def main():
    values=[]
    for yr,bars in years(SOURCE,2023,2026):
        values.extend(year_rows(yr,bars))
    f=pd.DataFrame(values,columns=["year","day","week","clock","bin","side","n","old","current","hit","bounce","step"])
    f.to_parquet(OUT/"spot_shanghai.parquet",index=False,compression="zstd")
    key=["year","day","clock","bin","side"]
    ordinary=f[f.n.eq(0)].set_index(key)[["hit","bounce"]]
    named=f[f.n.gt(0)].copy()
    for name,sign in (("lower",-1),("upper",1)):
        ix=named[key].copy()
        ix["bin"]+=sign
        ids=pd.MultiIndex.from_frame(ix)
        absent=~ids.isin(ordinary.index)
        ix.loc[absent,"bin"]+=sign
        other=ordinary.reindex(pd.MultiIndex.from_frame(ix))
        for m in ("hit","bounce"):
            named[name+"_"+m]=other[m].to_numpy()
        named[name+"_dist"]=np.where(absent,2.,1.)
    results=[]
    for label,g in (("all",named),("previous_only",named[named.old&~named.current]),("both",named[named.old&named.current])):
        for m in ("hit","bounce"):
            ctrl=(g["lower_"+m]*g.upper_dist+g["upper_"+m]*g.lower_dist)/(g.lower_dist+g.upper_dist)
            difference=(g[m]-ctrl).dropna()
            lo,hi=week_interval(difference,g.loc[difference.index,"day"])
            results.append(dict(group=label,metric=m,days=g.day.nunique(),n=g[m].count(),rate=g[m].mean(),
                                matched=len(difference),delta=difference.mean(),lo=lo,hi=hi))
    pd.DataFrame(results).to_csv(OUT/"spot_comparison.csv",index=False)
    results=[]
    for metric in ("hit","bounce"):
        v=named.groupby(["week","year","bin"])[metric].agg(["mean","count"]).reset_index()
        v=v[v["count"]>=2]
        prev=v.copy()
        prev["week"]=(pd.to_datetime(prev.week)+pd.Timedelta(days=7)).dt.strftime("%Y-%m-%d")
        pair=v.merge(prev,on=["week","year","bin"],suffixes=("","_previous"))
        current=pair["mean"].to_numpy();last=pair.mean_previous.to_numpy()
        lo,hi=rank_interval(current,last,pd.factorize(pair.week)[0])
        results.append(dict(metric=metric,matched=len(pair),weeks=pair.week.nunique(),
                            rho=spearmanr(current,last).statistic,lo=lo,hi=hi))
    pd.DataFrame(results).to_csv(OUT/"spot_correlations.csv",index=False)


if __name__=="__main__":
    main()
