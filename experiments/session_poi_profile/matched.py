"""Activity-matched placebo for switching or pausing after two matured shadow losses."""
import numpy as np
import pandas as pd
from numba import njit
from .study import OUT, week_interval


@njit(cache=True)
def replay(day,signal,fade,push,fade_end,push_end,bad,rotate,n_days):
    cash=np.zeros(n_days); opened=np.zeros(n_days,dtype=np.int64)
    unknown=np.zeros(n_days,dtype=np.int64)
    old=-1; busy=-1
    for i in range(len(signal)):
        d=day[i]
        if d!=old:
            busy=-1; old=d
        if signal[i]<busy or (bad[i] and not rotate): continue
        pnl=push[i] if bad[i] else fade[i]
        end=push_end[i] if bad[i] else fade_end[i]
        opened[d]+=1
        if np.isfinite(pnl):
            cash[d]+=pnl; busy=end
        else:
            unknown[d]+=1; busy=np.iinfo(np.int64).max
    return cash,opened,unknown


def run():
    f=pd.read_parquet(OUT/"known_states.parquet")
    calendar=pd.read_csv(OUT/"sessions.csv")
    all_scores=[]
    for (split,stage),g in f.groupby(["split","stage"]):
        g=g.sort_values(["day","ns","id"]).reset_index(drop=True)
        dates=sorted(calendar.loc[calendar.split==split,"day"])
        ds=pd.Categorical(g.day,categories=dates).codes.astype("int64"); nd=len(dates)
        arrays=(ds,g.ns.to_numpy(),g.fade.to_numpy(),g.push.to_numpy(),g.fade_end.to_numpy(),g.push_end.to_numpy())
        bad=g.loss2.to_numpy()
        clusters=[ix for ix in g.groupby(["day","phase","side"]).indices.values()
                  if len(ix)>1 and 0<bad[ix].sum()<len(ix)]
        # Fix common dates using all potential settlements. Each shuffled schedule sees the same dates.
        complete=np.ones(nd,dtype=bool)
        complete[ds[~np.isfinite(arrays[2])|~np.isfinite(arrays[3])]]=False
        for rotate in (False,True):
            cash,n,unk=replay(*arrays,bad,rotate,nd)
            assert unk[complete].sum()==0
            simulated=np.zeros((1000,nd)); ns=[]
            rng=np.random.default_rng(112926)
            for k in range(len(simulated)):
                flags=bad.copy()
                for ix in clusters:
                    flags[ix]=rng.permutation(bad[ix])
                s,num,_=replay(*arrays,flags,rotate,nd)
                simulated[k]=s
                ns.append(num[complete].sum())
            total=simulated[:,complete].sum(axis=1)
            observed=cash[complete].sum()
            delta=pd.Series((cash-simulated.mean(axis=0))[complete],index=np.array(dates)[complete])
            lo,hi,_=week_interval(delta)
            all_scores.append(dict(split=split,stage=stage,mode="rotate" if rotate else "pause",dates=complete.sum(),
                actual=observed,orders=n[complete].sum(),random_orders=np.mean(ns),null_mean=total.mean(),
                advantage=observed-total.mean(),daily_lo=lo,daily_hi=hi,
                null_p=(1+np.count_nonzero(total>=observed))/(1+len(total))))
    pd.DataFrame(all_scores).to_csv(OUT/"matched_activity.csv",index=False)


if __name__=="__main__":
    run()
