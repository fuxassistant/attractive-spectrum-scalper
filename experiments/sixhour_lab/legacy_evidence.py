"""Equal-calendar weekly comparison and a block-bootstrap sensitivity across evaluated GRU variants."""
from pathlib import Path

import numpy as np
import pandas as pd

from .legacy import RESULT


def gather():
    policies=[]
    for folder in sorted(RESULT.glob("*oneway*")):
        daily=folder/"turnover_days.parquet"
        if not daily.exists():
            continue
        d=pd.read_parquet(daily)
        d=d[(d.fee==.225)&d.arm.isin(["parent","all_1"])]
        if d.empty:
            continue
        for rule,g in d.groupby("arm"):
            rows=g[["day","pnl","entries"]].copy()
            rows["policy"]=folder.name+("_parent" if rule=="parent" else "_margin")
            policies.append(rows)
    for folder in RESULT.glob("*daily_matched_export"):
        table=folder/"flat_accounts.csv"
        if not table.is_file():
            continue
        d=pd.read_csv(table)
        for rule in ("spot_parent","spot_margin"):
            g=d[d.arm==rule]
            if g.empty:
                continue
            rows=g[["day","net","orders"]].rename(columns={"net":"pnl","orders":"entries"}).copy()
            rows["policy"]=folder.name.removesuffix("_matched_export")+"_"+rule.removeprefix("spot_")
            policies.append(rows)
    d=pd.concat(policies,ignore_index=True)
    d["day"]=pd.to_datetime(d.day)
    d["week"]=d.day.dt.to_period("W-SUN").dt.start_time
    ref=pd.read_csv(RESULT/"seed31_oneway0.225/weekly_results.csv")
    full=pd.DatetimeIndex(pd.to_datetime(ref.query("policy=='enriched_adaptive' and full_calendar_week").week))
    assert len(full)==87
    daily=d.pivot(index="day",columns="policy",values="pnl").sort_index()
    assert len(daily)==443 and daily.notna().all().all()
    weekly=daily.groupby(daily.index.to_period("W-SUN").start_time).sum().reindex(full)
    assert len(weekly)==87 and weekly.notna().all().all()
    weekly.to_parquet(RESULT/"variant_weekly.parquet")
    metrics=[]
    for name,g in d.groupby("policy"):
        w=weekly[name]
        active=g.entries>=2
        by_week=active.groupby(g.week).mean().reindex(full)
        active_weeks=by_week>=.5
        metrics.append(dict(policy=name,weeks=len(w),week_median=w.median(),green_weeks=(w>0).sum(),
            empty_weeks=(w==0).sum(),net=g.pnl.sum(),without_best3_days=g.pnl.sum()-g.pnl.nlargest(3).sum(),
            worst_week=w.min(),bottom_decile_week_mean=w[w<=w.quantile(.1)].mean(),worst_day=g.pnl.min(),
            median_day=g.pnl.median(),orders=g.entries.sum(),two_days=active.sum(),green_days=(g.pnl>0).sum(),
            active_green_days=(active&(g.pnl>0)).sum(),median_of_active_days=g.loc[active,"pnl"].median(),
            weeks_active=active_weeks.sum(),weeks_active_and_green=((w>0)&active_weeks).sum()))
    pd.DataFrame(metrics).to_csv(RESULT/"variant_scores.csv",index=False)
    return weekly


def compare(weekly):
    benchmark="seed31_oneway0.225_margin"
    diff=weekly.subtract(weekly[benchmark],axis=0).drop(columns=benchmark)
    v=diff.to_numpy()
    point=np.median(v,axis=0)
    rng=np.random.default_rng(312433)
    results=[]
    for block in (2,4):
        # Adjacent weekly observations stay together within each resampled block.
        starts=rng.integers(0,len(v)-block+1,size=(3000,int(np.ceil(len(v)/block))))
        ix=(starts[:,:,None]+np.arange(block)).reshape(len(starts),-1)[:,:len(v)]
        sim=np.median(v[ix],axis=1)
        std=sim.std(0)
        centered=np.divide(sim-point,std,out=np.zeros_like(sim),where=std>0)
        critical=np.quantile(np.max(np.abs(centered),axis=1),.95)
        for j,name in enumerate(diff.columns):
            results.append(dict(benchmark=benchmark,policy=name,block_weeks=block,policies=len(diff.columns),
                weeks=len(v),positive_difference=(v[:,j]>0).sum(),negative_difference=(v[:,j]<0).sum(),
                paired_median=point[j],difference_of_medians=weekly[name].median()-weekly[benchmark].median(),
                paired_low=np.quantile(sim[:,j],.025),paired_high=np.quantile(sim[:,j],.975),
                joint_low=point[j]-critical*std[j],joint_high=point[j]+critical*std[j]))
    pd.DataFrame(results).to_csv(RESULT/"variant_paired.csv",index=False)


if __name__=="__main__":
    compare(gather())
