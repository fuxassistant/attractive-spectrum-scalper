"""Matched GC-only controls for spot confirmation on the same candidate pool."""
import numpy as np
import pandas as pd

from experiments.poi_reversal_cost.controls import trade
from .source import OUT
from .spot_basis import base


def run():
    root=OUT/"spot/dom_study"
    x=pd.read_parquet(root/"cross_confirmation_inputs.parquet").query("wide and spot_move==spot_move")
    _,marks=base()
    x=x.merge(marks,on="id",validate="many_to_many")
    dates=sorted(pd.read_parquet(root/"market_coverage.parquet").day.unique())
    res=[]
    for (lag,cap),g in x.groupby(["lag_seconds","cap"]):
        g=g.sort_values(["day","signal","id"]).reset_index(drop=True)
        ds=pd.Categorical(g.day,categories=dates).codes.astype(np.int64)
        args=(ds,g.signal.to_numpy(),g.end.to_numpy(),g.pnl.to_numpy())
        admitted=(g.spot_move>=1-1e-8).to_numpy()
        observed,_=trade(*args,admitted,len(dates))
        wk=pd.to_datetime(g.day).dt.to_period("W-SUN")
        speed=np.searchsorted(np.array([15.,60.]),g.seconds)
        for strata,fields in (("day",[g.day]),("week_and_recovery_seconds",[wk,speed])):
            blocks=[v for v in g.groupby(fields).indices.values() if 0<admitted[v].sum()<len(v)]
            rng=np.random.default_rng(814048)
            null=[]
            for _ in range(1000):
                flag=admitted.copy()
                for ix in blocks:flag[ix]=rng.permutation(flag[ix])
                null.append(trade(*args,flag,len(dates))[0])
            random=np.stack(null)
            valid=np.isfinite(observed)&np.isfinite(random).all(axis=0)
            total=random[:,valid].sum(axis=1)
            real=observed[valid].sum()
            res.append(dict(lag_seconds=lag,cap=cap,strata=strata,swappable=sum(map(len,blocks)),common_days=valid.sum(),
                            actual=real,null_average=total.mean(),null_p05=np.quantile(total,.05),null_p95=np.quantile(total,.95),
                            share_at_least_actual=(total>=real-1e-8).mean()))
    pd.DataFrame(res).to_csv(root/"cross_confirmation_placebo.csv",index=False)


if __name__=="__main__":run()
