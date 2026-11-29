import numpy as np
import pandas as pd
from experiments.landmark_regimes.events import holm,week_interval
from .atlas_stats import joined
from .build import OUT


def cohort_pairs():
    f=pd.read_parquet(OUT/"birth_cohorts.parquet")
    keys=["day","source","kind","age","published"]
    v=f[f.bank=="clock"].merge(f[f.bank=="shift"],on=keys,suffixes=("_clock","_shift"),validate="one_to_one")
    v=v[((v.age=="next_week")&(v.days_clock>=3)&(v.days_shift>=3))|((v.age!="next_week")&(v.observed_slots_clock>0)&(v.observed_slots_shift>0))]
    v["diff"]=v.hit_clock.astype(float)-v.hit_shift.astype(float)
    v["period"]=np.where(v.day>="2026-08-01","test","earlier")
    rows=[]
    for (p,age),group in v.groupby(["period","age"]):
        for support,g in (("observed",group),("unbroken",group[~group.missing_clock&~group.missing_shift])):
            lo,hi=week_interval(g["diff"],g.day)
            rows.append(dict(period=p,age=age,support=support,n=len(g),dates=g.day.nunique(),actual=g.hit_clock.mean(),
                             shifted=g.hit_shift.mean(),delta=g["diff"].mean(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"paired_lifetimes.csv",index=False)


def evidence():
    f=joined()
    f=f[f.clock_n>0].copy()
    total=f.pw_duels+f.cw_duels
    score=(2+f.pw_bounces+f.cw_bounces)/(4+total)
    score_prev=(2+f.pw_bounces)/(4+f.pw_duels)
    rows=[]
    for scope,s,n in (("prior",score_prev,f.pw_duels),("both",score,total)):
        label=np.select([n<2,s>=.60,s<=.40],["thin","mostly_bounce","mostly_pass"],default="mixed")
        for (p,key),g in f.assign(bucket=label).groupby(["period","bucket"]):
            first=g[g.reject.eq(1)&g.accepted.ge(0)]
            rows.append(dict(period=p,history=scope,bucket=key,rows=len(g),duels=g.bounce_rate.count(),bounce=g.bounce_rate.mean(),
                             contacted=g.hit.sum(),hold_n=g.hold_rate.count(),hold=g.hold_rate.mean(),first_bounces=len(first),
                             later_accepted=first.accepted.mean(),changed_role_n=g.role_rate.count(),changed_role=g.role_rate.mean()))
    pd.DataFrame(rows).to_csv(OUT/"historical_strength.csv",index=False)
    samples=pd.read_parquet(OUT/"route_trials.parquet")
    d=samples[(samples.period=="test")&(samples.age!="fresh")].drop_duplicates(["rid","source","clock"])
    results=[]
    for (source,clock),g in d.groupby(["source","clock"]):
        for m in ("hit","bounce_rate"):
            v=g.dropna(subset=m+"_delta")
            if v.day.nunique()<10 or v.week.nunique()<4:
                continue
            sums=v.groupby("week")[m+"_delta"].sum().to_numpy()
            signs=1-2*((np.arange(2**len(sums))[:,None]>>np.arange(len(sums)))%2)
            null=np.abs(signs@sums)
            results.append(dict(source=source,clock=clock,metric=m,n=len(v),days=v.day.nunique(),weeks=len(sums),
                                effect=v[m+"_delta"].mean(),p=(null>=abs(sums.sum())-1e-10).mean()))
    reg=pd.DataFrame(results)
    reg["holm"]=holm(reg.p)
    reg.to_csv(OUT/"pair_multiplicity.csv",index=False)


if __name__=="__main__":
    cohort_pairs()
    evidence()
