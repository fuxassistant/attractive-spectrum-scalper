from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .build import OUT,MIN,read_all,week_of
from .two_levels import trade_to_area
from .paths import index_at
from experiments.brick_risk_player.build import tape
from experiments.landmark_regimes.events import week_interval


def replay(job):
    day,rows=job
    data=tape(day)
    raw,t,b,a,seg=data
    out=[]
    for row in rows:
        i=index_at(raw,t,seg,row.signal)
        mid=(b[i]+a[i])/20
        s=row.trade_side
        stop=row.bin*.5-s*2
        end=min(row.signal+15*MIN,row.deadline)
        constant=trade_to_area(data,row.signal,s,mid+s*5.5,stop,end)[0]
        local=np.nan
        if pd.notna(row.left) and pd.notna(row.right):
            low=trade_to_area(data,row.signal,s,row.left*.5-s*.5,stop,end)[0]
            high=trade_to_area(data,row.signal,s,row.right*.5-s*.5,stop,end)[0]
            local=(low*(row.right-row.target_bin)+high*(row.target_bin-row.left))/(row.right-row.left)
        out.append(dict(rid=row.rid,day=day,period=row.period,clock=row.clock,real=row.route_cash,
                        mirror=row.mirror_cash,constant=constant,neutral=local))
    return out


def main():
    ledger=pd.read_parquet(OUT/"two_level_ledger.parquet")
    f=ledger[(ledger.bank=="clock")&(ledger.rule=="role")&(ledger.target_ns>=0)].copy()
    births=read_all("births").query("bank=='clock'")
    symbol=read_all("slots").groupby("day").symbol.first()
    jobs=[]
    for day,g in f.groupby("day"):
        old=(pd.Timestamp(week_of(day))-pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        hist=births[(births.day>=old)&(births.day<=day)&births.symbol.eq(symbol[day])]
        lows=[];highs=[]
        for r in g.itertuples():
            levels=set(hist.loc[hist.published<=r.now,"bin"])
            assert r.target_bin in levels
            lows.append(next((r.target_bin-d for d in (1,2) if r.target_bin-d not in levels),np.nan))
            highs.append(next((r.target_bin+d for d in (1,2) if r.target_bin+d not in levels),np.nan))
        jobs.append((day,list(g.assign(left=lows,right=highs).itertuples(index=False,name=None))))
    # A fixed column layout keeps job payloads portable on Windows.
    from types import SimpleNamespace
    cols=list(f.columns)+["left","right"]
    jobs=[(day,[SimpleNamespace(**dict(zip(cols,row))) for row in rows]) for day,rows in jobs]
    with ProcessPoolExecutor(2) as pool:
        facts=pd.DataFrame(row for batch in pool.map(replay,jobs) for row in batch)
    facts.to_parquet(OUT/"target_controls.parquet",index=False)
    results=[]
    for period,group in facts.groupby("period"):
        for control in ("constant","neutral","mirror"):
            v=group.dropna(subset=["real",control])
            diff=v.real-v[control]
            lo,hi=week_interval(diff,v.day)
            coin=np.nan
            top=np.nan
            if control=="mirror":
                rng=np.random.default_rng(11223)
                random=np.where(rng.random((3000,len(v)))<.5,v.real.to_numpy(),v.mirror.to_numpy()).sum(axis=1)
                coin,top=np.quantile(random,[.025,.975])
            results.append(dict(period=period,control=control,matched=len(v),days=v.day.nunique(),real=v.real.sum(),
                                other=v[control].sum(),delta=diff.sum(),delta_per_trade=diff.mean(),lo=lo,hi=hi,
                                coin_lo=coin,coin_hi=top))
    pd.DataFrame(results).to_csv(OUT/"target_comparison.csv",index=False)


if __name__=="__main__":
    main()
