"""Shared random relabelings of the paid pass/fade choice across three design dimensions."""
from pathlib import Path
import numpy as np
import pandas as pd
from .phase_range_minutes import SAVE
from .phase_hybrid import SOURCE


def family_data():
    paths=sorted((SOURCE/"quarter_check/days").glob("*.parquet"))
    dates=pd.DatetimeIndex(pd.to_datetime([p.stem for p in paths]))
    cols=["uid","date","source","kind","phase","decision_ns","release"]
    bins=("phase_end","renko")
    for clock in bins:
        for action in ("pass","reflect"):
            cols.append(f"{clock}_real_{action}_100")
            cols.append(f"{clock}_mirror_{action}_100")
    frames=[]
    for path in paths:
        d=pd.read_parquet(path)
        if len(d):
            frames.append(d[cols])
    reg=pd.concat(frames,ignore_index=True)
    families={}
    for (source,kind),grp in reg.groupby(["source","kind"]):
        for clock in bins:
            from experiments.sixhour_flow.quarter_eval import first_slots
            panel=grp.sort_values(["date","decision_ns","uid"]).reset_index(drop=True)
            pair=[f"{clock}_{bank}_{action}_100" for bank in ("real","mirror") for action in ("pass","reflect")]
            g=first_slots(panel,panel[pair].notna().all(axis=1).to_numpy())
            f=g[["date","phase",f"{clock}_real_pass_100",f"{clock}_real_reflect_100"]].copy()
            f.columns=["date","phase","pass","reflect"]
            f["supported"]=g.supported.to_numpy()
            f["di"]=dates.searchsorted(pd.to_datetime(f.date))
            families[(source,kind,clock)]=f
    return families,dates


def scores(data,dates,flip,split,complete_only):
    pre=data.date<"2026-04-01"
    which=dates[(dates>=split[0])&(dates<=split[1])]
    day_ids=dates.searchsorted(which)
    week=which.to_period("W")
    n=flip.shape[1]
    net=np.zeros((len(dates),n))
    for ph in ("London","Overlap","NY"):
        learn=data[pre & data.phase.eq(ph)].dropna(subset=["pass","reflect"]).tail(20)
        if len(learn)<8:
            continue
        marks=flip[learn.di.to_numpy()]
        p=learn["pass"].to_numpy()[:,None]
        r=learn["reflect"].to_numpy()[:,None]
        pass_avg=np.where(marks,r,p).mean(0)
        fade_avg=np.where(marks,p,r).mean(0)
        side=np.where(pass_avg>=fade_avg,1,-1)
        side[np.maximum(pass_avg,fade_avg)<=0]=0
        g=data[(data.date>=split[0])&(data.date<=split[1])&data.phase.eq(ph)]
        if g.empty:
            continue
        ids=g.di.to_numpy()
        p=g["pass"].to_numpy()[:,None]
        r=g["reflect"].to_numpy()[:,None]
        sign=np.where(flip[ids],-side,side)
        cash=np.where(sign==1,p,np.where(sign==-1,r,0.))
        invalid=~g.supported.to_numpy()|~np.isfinite(p[:,0]+r[:,0])
        cash[invalid]=np.where(sign[invalid]==0,0.,np.nan)
        net[ids]+=cash
    weeks=[]
    for period in week.unique():
        ix=day_ids[week==period]
        if complete_only and len(ix)!=5:
            continue
        weeks.append(net[ix].sum(0))
    if not weeks:
        return np.full(n,np.nan),0
    values=np.array(weeks)
    # Each draw has its own decisions to enter or abstain. Only a chosen invalid
    # execution censors that draw's calendar week, matching the reference.
    return np.nanmedian(values,axis=0),int(np.isfinite(values[:,0]).sum())


def run():
    arms,dates=family_data()
    rng=np.random.default_rng(935442)
    draws=2048
    methods={}
    for design,size in (("day",1),("two_observed_dates",2),("week",0)):
        ids=np.arange(len(dates))//size if size else pd.factorize(dates.to_period("W"))[0]
        sign=rng.integers(0,2,size=(ids.max()+1,draws),dtype=np.int8).astype(bool)
        methods[design]=np.column_stack([np.zeros(len(dates),bool),sign[ids]])
    rows=[]
    for split,window in (("spring",("2026-04-01","2026-05-31")),("summer",("2026-06-01","2026-09-01")),
                         ("september",("2026-09-02","2026-09-25"))):
        for design,flips in methods.items():
            for strict in (False,True):
                vectors=[]
                sizes=[]
                for label,data in arms.items():
                    v,n=scores(data,dates,flips,window,strict)
                    vectors.append(v)
                    sizes.append(n)
                matrix=np.stack(vectors)
                max_null=np.nanmax(matrix[:,1:],axis=0)
                for i,label in enumerate(arms):
                    observed=matrix[i,0]
                    actual_null=matrix[i,1:]
                    actual_null=actual_null[np.isfinite(actual_null)]
                    joint=max_null[np.isfinite(max_null)]
                    rows.append(dict(split=split,design=design,five_days=strict,source=label[0],kind=label[1],
                                horizon=label[2],families=len(arms),draws=draws,weeks=sizes[i],actual=observed,
                                usable_draws=len(actual_null),joint_draws=len(joint),
                                null_median=np.median(actual_null),null95=np.quantile(actual_null,.95),
                                one_rule_p=(1+np.sum(actual_null>=observed-1e-7))/(len(actual_null)+1),
                                family_median=np.median(joint),family95=np.quantile(joint,.95),
                                family_p=(1+np.sum(joint>=observed-1e-7))/(len(joint)+1)) if np.isfinite(observed) and len(actual_null)
                                else dict(split=split,design=design,five_days=strict,source=label[0],kind=label[1],
                                horizon=label[2],families=len(arms),draws=draws,weeks=sizes[i],actual=np.nan))
    pd.DataFrame(rows).to_csv(SAVE/"phase_family_null.csv",index=False)


if __name__=="__main__":
    run()
