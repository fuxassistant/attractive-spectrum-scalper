"""Matched sides and clock placebos for the historical actor's actual closed trade episodes."""
import argparse
from datetime import datetime,timezone
import time

import numpy as np
import pandas as pd

from .legacy import RESULT, SCRATCH
from .weekly import scores


def audit(cost,until):
    out=RESULT/f"seed31_oneway{cost:g}"
    if (out/"trade_direction_null.csv").is_file():
        return
    while not (out/"trade_alternatives.csv").is_file():
        if datetime.now(timezone.utc)>=until:
            return
        time.sleep(25)
    f=pd.read_parquet(out/"trade_paths.parquet")
    src=SCRATCH/"market_repr_v1"/"lines"
    cols=["timestamp_ms","available_ms","open","close","sma_30","sma_90","target_phase"]
    tape=pd.concat([pd.read_parquet(p,columns=cols) for p in sorted(src.glob("*.parquet"))
                    if p.stem[:4] in ("2024","2025","2026")],ignore_index=True)
    t=tape.available_ms.to_numpy()
    start=t.searchsorted(f.signal.to_numpy())
    assert np.array_equal(t[start],f.signal)
    close=tape.close.to_numpy()
    sma30=tape.sma_30.to_numpy()
    sma90=tape.sma_90.to_numpy()
    phase=tape.target_phase.to_numpy()
    assert np.all(start>=15)
    assert np.allclose(close[start],tape.close.to_numpy()[start])
    x=dict(gru=f.side.to_numpy(),long=np.ones(len(f)),short=-np.ones(len(f)),
           sma_trend=np.sign(sma30[start]-sma90[start]),
           recent_15m=np.where(t[start]-t[start-15]==15*60000,np.sign(close[start]-close[start-15]),0.),
           sma_fade=np.sign(sma90[start]-sma30[start]))
    move=f.original_exit.to_numpy()-f.original_entry.to_numpy()
    f["day"]=pd.to_datetime(f.end,unit="ms").dt.normalize()
    f["entry_day"]=pd.to_datetime(f.start,unit="ms").dt.normalize()
    f["week"]=f.entry_day.dt.to_period("W-SUN").dt.start_time
    dates=pd.DatetimeIndex(sorted(set(f.day)|set(f.entry_day)))
    daily=pd.DataFrame(index=dates)
    reports=[]
    for name,side in x.items():
        cash=side*move-np.abs(side)*2*cost
        d=pd.Series(cash).groupby(f.day).sum().reindex(dates,fill_value=0.)
        n=pd.Series(side!=0).groupby(f.entry_day).sum().reindex(dates,fill_value=0)
        if name=="gru":
            assert np.allclose(cash,f.parent)
        daily[name]=d
        reports.append(dict(policy=name,**scores(d,n)))
    pd.DataFrame(reports).to_csv(out/"trade_direction_controls.csv",index=False)
    daily.to_csv(out/"trade_direction_days.csv",index_label="day")
    # Placebo preserving all entry and exit clocks; pay an identical round trip
    # even if adjacent resampled sides agree. Holding length is an ex-post
    # matching variable for inference only, never passed to any trading action.
    f["length_class"]=pd.cut(f.duration,[0,6,15,30,60,240,np.inf],include_lowest=True,labels=False)
    actual=x["gru"].copy()
    r=np.random.default_rng(20261129)
    rng_results=[]
    exit_week=f.day.dt.to_period("W-SUN").dt.start_time
    codes,calendar=pd.factorize(exit_week,sort=True)
    costs=np.bincount(codes,weights=np.repeat(2*cost,len(f)))
    for match in (["week","phase"],["week","phase","length_class"]):
        groups=list(f.groupby(match,observed=True).indices.values())
        eligible=sum(len(idx) for idx in groups if np.unique(actual[idx]).size>1)
        original=np.bincount(codes,weights=actual*move)-costs
        null=[]
        for rep in range(699):
            control=actual.copy()
            for idx in groups:
                if len(idx)>1:
                    control[idx]=r.permutation(actual[idx])
            a=np.bincount(codes,weights=control*move)-costs
            null.append([a.sum(),np.median(a),np.median(original-a)])
        arr=np.array(null)
        for k,metric,real in ((0,"sum",original.sum()),(1,"median_week",np.median(original)),
                              (2,"paired_weekly_gain",0.)):
            q=np.quantile(arr[:,k],[.025,.50,.975])
            # For the paired gain column the counterfactual is zero and the
            # sign of the computed distribution directly describes superiority.
            p=(1+(np.sum(arr[:,k]<=0.) if k==2 else np.sum(arr[:,k]>=real)))/(len(arr)+1)
            rng_results.append(dict(match="+".join(match),metric=metric,actual=real,n=len(f),
                swappable_rows=eligible,weeks=len(calendar),q025=q[0],q50=q[1],q975=q[2],
                upper_tail_probability=p,draws=len(arr)))
    pd.DataFrame(rng_results).to_csv(out/"trade_direction_null.csv",index=False)
    # Shift both ends by the same number of minutes. A shifted control is only
    # comparable when both quoted opens exist in the original calendar phases.
    stamps=tape.timestamp_ms.to_numpy()
    prices=tape.open.to_numpy()
    i,j=stamps.searchsorted(f.start),stamps.searchsorted(f.end)
    shift_rows=[]
    for delta in (-12,-6,-3,3,6,12):
        step=60000*delta
        l,u=stamps.searchsorted(f.start+step),stamps.searchsorted(f.end+step)
        ok=(l<len(stamps)) & (u<len(stamps))
        l=np.minimum(l,len(stamps)-1);u=np.minimum(u,len(stamps)-1)
        ok &= (stamps[l]==f.start+step)&(stamps[u]==f.end+step)&(phase[l]==phase[i])&(phase[u]==phase[j])
        ok &= f.continuous.to_numpy() & (u-l==j-i)
        paid=x["gru"][ok]*(prices[u[ok]]-prices[l[ok]])-2*cost
        g=pd.DataFrame(dict(original=f.loc[ok,"parent"].to_numpy(),control=paid,
                            week=exit_week[ok].to_numpy())).groupby("week").sum()
        shift_rows.append(dict(minutes=delta,support=int(ok.sum()),weeks=len(g),
            original=g.original.sum(),shifted=g.control.sum(),original_median=g.original.median(),
            shift_median=g.control.median(),paired_gain=(g.original-g.control).median(),
            improved_weeks=(g.original>g.control).sum()))
    pd.DataFrame(shift_rows).to_csv(out/"trade_clock_null.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--until",required=True)
    args=p.parse_args()
    for fee in (.10,.225,.25,.20):
        audit(fee,datetime.fromisoformat(args.until))
