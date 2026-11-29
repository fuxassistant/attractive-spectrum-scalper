"""Compare fast, efficient arrivals to similar slower arrivals without matching on outcomes."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .dataset import OUT
from .direct_week import source
from .touch_account import split_groups


def pair(people,classifier):
    pairs=[]
    for (split,clock,side),g in people.groupby(["split","clock","side"]):
        left=g[g[classifier]];right=g[~g[classifier]]
        if left.empty or right.empty:continue
        def gap(col,fn=lambda v:v):
            return abs(fn(left[col].to_numpy())[:,None]-fn(right[col].to_numpy())[None,:])
        minute_gap=gap("contact_minutes",np.log1p)
        spread_gap=gap("contact_spread")
        goal_gap=gap("remain")
        kind_gap=left.kind.to_numpy()[:,None]!=right.kind.to_numpy()[None,:]
        dd=np.abs((pd.to_datetime(left.day).to_numpy()[:,None]-pd.to_datetime(right.day).to_numpy()[None,:])/np.timedelta64(1,"D"))
        allowed=(minute_gap<=.7)&(spread_gap<=.5)&(goal_gap<=3.)&(dd<=45)
        cost=minute_gap/.7+spread_gap/.5+goal_gap/3.+kind_gap*.3+dd/45.
        rows,cols=linear_sum_assignment(np.where(allowed,cost,1.e5))
        for i,j in zip(rows,cols):
            if not allowed[i,j]:continue
            a,b=left.iloc[i],right.iloc[j]
            pairs.append(dict(classifier=classifier,split=split,clock=clock,side=side,strong=a.id,weak=b.id,
                              day=a.day,weak_day=b.day,price_gap=goal_gap[i,j],date_distance=dd[i,j],
                              contact_minutes=a.contact_minutes,weak_contact_minutes=b.contact_minutes,
                              spread=a.contact_spread,weak_spread=b.contact_spread,same_kind=not kind_gap[i,j]))
    return pd.DataFrame(pairs)


def run():
    f,_=source()
    pre,threshold=split_groups(pd.read_parquet(OUT/"touch_prefixes.parquet"),f)
    p=pd.read_parquet(OUT/"touch_races.parquet").query("anchor=='edge'")
    people=pre[pre.contact_state.eq(1)].merge(f[["id","side","clock","remain","kind"]],on="id",validate="one_to_one")
    samples=pd.concat([pair(people,z) for z in ["initial_strong","arrival_strong","three_forward"]],ignore_index=True)
    samples.to_csv(OUT/"touch_matched_pairs.csv",index=False)
    rows=[]
    for radius,paths in p.groupby("radius"):
        one=samples.merge(paths[["id","status","continuation","recoil"]],left_on="strong",right_on="id").drop(columns="id")
        both=one.merge(paths[["id","status","continuation","recoil"]],left_on="weak",right_on="id",suffixes=("_strong","_weak"))
        for (classifier,split),g in both.groupby(["classifier","split"]):
            k=g.status_strong.gt(0)&g.status_weak.gt(0)
            t=g[k]
            cash=g[g.continuation_strong.notna()&g.continuation_weak.notna()]
            rows.append(dict(radius=radius,classifier=classifier,split=split,
                             pairs=len(g),both_resolved=len(t),strong_continues=t.status_strong.eq(1).sum(),
                             weak_continues=t.status_weak.eq(1).sum(),
                             probability_delta=t.status_strong.eq(1).mean()-t.status_weak.eq(1).mean(),
                             strong_cont_weak_recoil=(t.status_strong.eq(1)&t.status_weak.eq(2)).sum(),
                             strong_recoil_weak_cont=(t.status_strong.eq(2)&t.status_weak.eq(1)).sum(),
                             cash_pairs=len(cash),continue_cash_delta=(cash.continuation_strong-cash.continuation_weak).mean(),
                             avg_days_apart=g.date_distance.mean(),median_minutes_gap=(g.contact_minutes-g.weak_contact_minutes).abs().median(),
                             avg_spread_gap=(g.spread-g.weak_spread).abs().mean(),same_kind=g.same_kind.mean()))
    pd.DataFrame(rows).to_csv(OUT/"touch_matched_results.csv",index=False)


if __name__=="__main__":run()
