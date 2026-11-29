"""Check whether the learned first-fill liquidation selects better tickets at equal activity."""
import numpy as np
import pandas as pd

from .fifo_first_fill import OUT


def run():
    rows=[]
    variants=[("receipt",OUT), *[(str(k)+"s",OUT/("wait_"+str(k)+"s")) for k in (3,30,120)],
              *[(str(k)+"usd",OUT/("brick_"+str(k))) for k in (1,2)]]
    ledgers=[]
    for delay,folder in variants:
        frame=pd.read_parquet(folder/"states.parquet")
        ledger=pd.read_csv(folder/"days.csv").pivot(index="day",columns="policy",values="net")
        ledgers.append((ledger.weekly_cash-ledger.hold).rename(delay))
        for name,left,right in [("spring","2026-04-01","2026-05-31"),("summer","2026-06-01","2026-09-01"),
                                ("september","2026-09-02","2026-09-25")]:
            g=frame[frame.day.between(left,right)&frame.active&frame.delta.notna()&frame.predicted_increment.notna()].copy()
            g=g.sort_values(["day","decision","id"]).reset_index(drop=True)
            selected=g.predicted_increment.to_numpy()>0
            delta=g.delta.to_numpy()
            null=np.zeros(1024)
            rand=np.random.default_rng(15084)
            exchangeable=0
            for ix in g.groupby("day").indices.values():
                count=selected[ix].sum()
                if count==0:
                    continue
                if count==len(ix):
                    null+=delta[ix].sum()
                    continue
                exchangeable+=1
                ranks=np.argsort(rand.uniform(size=(1024,len(ix))),axis=1)
                null+=delta[ix][ranks[:,:count]].sum(1)
            actual=delta[selected].sum()
            rows.append(dict(period=name,clock=delay,eligible=len(g),commands=selected.sum(),switchable_dates=exchangeable,
                             observed_additional_cash=actual,random_median=np.median(null),
                             random025=np.quantile(null,.025),random975=np.quantile(null,.975),
                             as_good=(null>=actual-1e-9).sum(),draws=len(null)))
    pd.DataFrame(rows).to_csv(OUT/"matched_controls.csv",index=False)
    daily=pd.concat(ledgers,axis=1)
    daily.index=pd.to_datetime(daily.index)
    calendar=pd.bdate_range(daily.index.min(),daily.index.max())
    days=daily.reindex(calendar)
    group=days.groupby(days.index.to_period("W"))
    full=group.sum().where(group.count().eq(5)).dropna()
    statistical=[]
    for period,start,end in [("all","2026-04-01","2026-09-25"),("summer","2026-06-01","2026-09-01")]:
        w=full[(full.index.start_time>=start)&(full.index.end_time.normalize()-pd.Timedelta(days=2)<=end)]
        mat=w.to_numpy()
        if len(w)<4:
            continue
        base=np.median(mat,axis=0)
        rng=np.random.default_rng(92533)
        ix=(rng.integers(0,len(w)-1,size=(4096,(len(w)+1)//2,1))+np.arange(2)).reshape(4096,-1)[:,:len(w)]
        boot=np.median(mat[ix],axis=1)
        critical=np.quantile(np.max(np.abs(boot-base),axis=1),.95)
        for j,c in enumerate(w.columns):
            statistical.append(dict(period=period,clock=c,full_five_day_weeks=len(w),positive=(mat[:,j]>1e-8).sum(),
                median_paired=base[j],single_lo=np.quantile(boot[:,j],.025),single_hi=np.quantile(boot[:,j],.975),
                six_clock_lo=base[j]-critical,six_clock_hi=base[j]+critical))
    pd.DataFrame(statistical).to_csv(OUT/"six_clock_uncertainty.csv",index=False)


if __name__=="__main__":
    run()
