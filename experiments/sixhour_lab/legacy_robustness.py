"""Whole-week uncertainty and multiplicity across the tested turnover gates."""
import numpy as np
import pandas as pd

from .legacy import RESULT


def check(folder):
    history=pd.read_parquet(folder/"turnover_days.parquet")
    ref=pd.read_csv(folder/"weekly_results.csv")
    full=ref.query("policy=='enriched_adaptive' and full_calendar_week").week
    rows=[]
    seed=23920
    for fee,g in history.groupby("fee"):
        d=g.pivot(index="day",columns="arm",values="pnl")
        d.index=pd.to_datetime(d.index)
        w=d.groupby(d.index.to_period("W-SUN").start_time).sum()
        w=w[w.index.isin(pd.to_datetime(full))]
        names=[name for name in d if name.startswith("all_") or name.startswith("enter_")]
        assert len(names)==8 and w.notna().all().all()
        rng=np.random.default_rng(seed)
        for period,ww in (("all",w),("2025",w[(w.index.year==2025)&((w.index+pd.Timedelta(days=6)).year==2025)]),
                          ("2026",w[w.index.year==2026])):
            if len(ww)<4:
                continue
            base=ww.parent.to_numpy()
            pay=ww[names].to_numpy()
            gain=pay-base[:,None]
            observed=np.median(gain,axis=0)
            n=len(ww)
            idx=rng.integers(0,n-1,(4096,(n+1)//2))
            idx=np.stack([idx,idx+1],axis=2).reshape(4096,-1)[:,:n]
            # Both signs change together across all models and the two adjacent
            # calendar weeks. The test assumes blockwise sign-exchangeability.
            sign=rng.choice([-1,1],size=(4096,(n+1)//2)).repeat(2,axis=1)[:,:n]
            null=np.median(sign[:,:,None]*gain[None,:,:],axis=1)
            family=null.max(axis=1)
            med=np.median(pay[idx],axis=1)
            delta=np.median(gain[idx],axis=1)
            dmed=med-np.median(base[idx],axis=1)[:,None]
            for j,name in enumerate(names):
                rows.append(dict(fee=fee,period=period,arm=name,weeks=n,arm_median=np.median(pay[:,j]),
                    base_median=np.median(base),improved_weeks=np.sum(gain[:,j]>0),
                    paired_gain=observed[j],median_difference=np.median(pay[:,j])-np.median(base),
                    median_lower=np.quantile(med[:,j],.025),median_upper=np.quantile(med[:,j],.975),
                    paired_lower=np.quantile(delta[:,j],.025),paired_upper=np.quantile(delta[:,j],.975),
                    diff_lower=np.quantile(dmed[:,j],.025),diff_upper=np.quantile(dmed[:,j],.975),
                    sign_p=(1+np.sum(null[:,j]>=observed[j]))/(1+len(null)),
                    eight_gate_max_p=(1+np.sum(family>=observed[j]))/(1+len(family)),
                    worst_week=pay[:,j].min(),net_after_best_week=pay[:,j].sum()-pay[:,j].max()))
    pd.DataFrame(rows).to_csv(folder/"turnover_robustness.csv",index=False)


if __name__=="__main__":
    for p in sorted(RESULT.glob("*_oneway*")):
        if (p/"turnover_scores.csv").is_file() and not (p/"turnover_robustness.csv").is_file():
            check(p)
