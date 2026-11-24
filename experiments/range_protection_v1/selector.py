"""At first profitable decision compare hold, close and profit-lock on identical entries."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from .protection import OUT
from experiments.range_game_v1 import state
from experiments.range_game_v1.guarded import DEST
from experiments.range_game_v1.run import cohorts

def run():
    arms=["hard","cash_now","lock_half"]
    cash=pd.read_parquet(OUT/"protection.parquet").pivot(index="episode_id",columns="policy",values="net")
    legs={r.episode_id:r for r in pd.read_parquet(DEST/"trades.parquet").query("variant=='active' and mode=='hard'").itertuples()}
    xs=[]
    ids=[]
    for year in (2024,2025,2026):
        for s in state.load_year(year):
            eid=s["episode_id"]
            if eid not in legs: continue
            r=legs[eid]
            w=s["upper"][r.entry]-s["lower"][r.entry]
            # Reconstruct the gate from live closes, baseline barriers take priority.
            for t in range(r.entry+1,min(r.entry+9,120)):
                mark=s["signal_close"][t]
                mid=(s["lower"][r.entry]+s["upper"][r.entry])/2
                if not s["valid"][t] or r.side*(mark-mid)>=0 or r.side*(mark-r.stop)<=0: break
                profit=r.side*(mark-r.entry_price)-.5
                if profit>=.25*max(.2,.25*w):
                    xs.append(np.r_[s["x"][t],r.side,t-r.entry,profit/w,r.side*(mid-mark)/w])
                    ids.append(eid)
                    break
    x=np.asarray(xs)
    labels=cash.loc[ids,arms].to_numpy()
    days=pd.to_datetime(ids,unit="m",utc=True)
    fit=(days.year==2024)&np.isfinite(labels).all(1)
    m=ExtraTreesRegressor(n_estimators=16,max_depth=4,min_samples_leaf=30,random_state=185).fit(x[fit],(labels-labels[:,0:1])[fit,1:])
    actions=np.column_stack([np.zeros(len(x)),m.predict(x)]).argmax(1)
    result=cash.hard.copy()
    result.loc[ids]=labels[np.arange(len(x)),actions]
    dates=pd.Series(pd.to_datetime(cash.index,unit="m",utc=True).strftime("%Y-%m-%d"),index=cash.index)
    rows=[]
    for k,ds in cohorts(dates).items():
        if k=="2024": continue
        sel=dates.isin(ds)
        a=actions[np.isin(ids,dates.index[sel])]
        rows.append(dict(cohort=k,train=fit.sum(),gates=len(a),hold=(a==0).sum(),close=(a==1).sum(),lock=(a==2).sum(),net=result[sel].sum(),baseline=cash.hard[sel].sum()))
    pd.DataFrame(rows).to_csv(OUT/"selector.csv",index=False)
if __name__=="__main__":
    run()
