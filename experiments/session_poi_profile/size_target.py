"""Can predicted available movement actually justify a farther cash target?"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .study import OUT, CUT, design, ridge, book, week_interval


def run():
    states=pd.read_parquet(OUT/"known_states.parquet")
    room=pd.read_parquet(OUT/"magnitudes.parquet",columns=["id","room15"])
    days=pd.read_csv(OUT/"sessions.csv")
    rows=[]; calibrations=[]
    for stage,g in states.merge(room,on="id",validate="one_to_one").groupby("stage"):
        g=g.reset_index(drop=True)
        train=g.split.eq("train")&(g.deadline+100_000_000<CUT)
        pred=ridge(design(g,"local"),g.room15,train)
        cuts=np.quantile(pred[train & (g.remaining>=15)],[.25,.5,.75])
        large=(g.remaining>=15)&(pred>=cuts[-1])
        for split,part in g.groupby("split"):
            dates=days.loc[days.split==split,"day"]
            valid=part.room15.notna()
            for group,k in part[valid].groupby(np.searchsorted(cuts,pred[part.index][valid])):
                calibrations.append(dict(stage=stage,split=split,quartile=group+1,n=len(k),
                    forecast=np.median(pred[k.index]),realized=k.room15.median()))
            for arm in ("fade","push"):
                ref=None
                for policy,choices in [("near",np.full(len(part),arm)),("far",np.full(len(part),arm+"4")),
                    ("widen_high",np.where(large[part.index],arm+"4",arm)),
                    ("only_high_far",np.where(large[part.index],arm+"4","wait"))]:
                    led=book(part,choices)
                    daily=led.groupby("day").pnl.agg(["size","count","sum"]).reindex(dates,fill_value=0)
                    net=daily["sum"].where(daily["size"]==daily["count"])
                    if ref is None: ref=net
                    delta=(net-ref).dropna()
                    lo,hi,_=week_interval(delta)
                    rows.append(dict(stage=stage,split=split,arm=arm,policy=policy,opens=len(led),
                           known_days=net.count(),complete_cash=net.sum(),paired_days=len(delta),diff=delta.sum(),
                           ci_low=lo,ci_high=hi,full_net=net.sum(min_count=len(dates))))
    pd.DataFrame(rows).to_csv(OUT/"size_target.csv",index=False)
    pd.DataFrame(calibrations).to_csv(OUT/"amplitude_quartiles.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
