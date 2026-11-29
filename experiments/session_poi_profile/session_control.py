"""Median-optimal and recent reference forecasts for session magnitude."""
import numpy as np
import pandas as pd
from .study import OUT,week_interval


def run():
    days=pd.read_csv(OUT/"sessions.csv").sort_values("day").reset_index(drop=True)
    p=pd.read_csv(OUT/"phase_predictions.csv")
    rows=[]
    for (phase,target),g in p[p.model=="earlier"].groupby(["phase","target"]):
        y=days[phase+"_"+target]
        fixed=y[days.split=="train"].median()
        # Use past phase observations only. History is within contract for recent baselines.
        group=days.groupby("symbol")[phase+"_"+target]
        recent=group.transform(lambda z:z.shift(1).rolling(5,min_periods=1).median()).fillna(fixed)
        yesterday=(pd.to_datetime(days.day)-pd.offsets.BDay()).dt.strftime("%Y-%m-%d")
        prior=days.set_index(["day","symbol"])[phase+"_"+target].reindex(
                pd.MultiIndex.from_arrays([yesterday,days.symbol])).reset_index(drop=True).fillna(fixed)
        forecasts=pd.DataFrame(dict(day=days.day,split=days.split,recent5=recent,previous=prior,train_median=fixed))
        s=g.merge(forecasts,on="day",validate="one_to_one")
        for split,part in s.groupby("split"):
            for ref in ("train_median","recent5","previous"):
                err=(part.actual-part[ref]).abs()
                current=(part.actual-part.pred).abs()
                delta=pd.Series((err-current).to_numpy(),index=part.day)
                lo,hi,_=week_interval(delta)
                rows.append(dict(phase=phase,target=target,split=split,reference=ref,n=len(part),
                    reference_mae=err.mean(),earlier_mae=current.mean(),gain=delta.mean(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"phase_controls.csv",index=False)


if __name__=="__main__":
    run()
