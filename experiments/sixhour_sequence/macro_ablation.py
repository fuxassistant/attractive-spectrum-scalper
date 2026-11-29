"""Attribute cached risk forecasts to previously observed spread, range and one-second reversals."""
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from experiments.small_take_player.inputs import folder
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS
from .dataset import OUT
from .macro_forecast import score_cohort


def daily(g):
    day=g.day.iat[0];store=folder(day)/"seconds.parquet"
    grid=pd.read_parquet(store,columns=["t","seg","bid","ask"]) if store.exists() else None
    raw=None if grid is not None else tape(day)
    rows=[]
    for r in g.itertuples():
        tt=r.available_until+np.arange(-10,1,dtype=np.int64)*NS
        if grid is None:
            pub,t,b,a,sg=raw
            k=t.searchsorted(tt,"right")-1;j=pub.searchsorted(tt,"right")-1
            valid=min(k[0],j[0])>=0 and tt[-1]<=pub[-1] and max(tt-pub[j])<=15*NS
            seg=sg[k];bid=b[k]/10.;ask=a[k]/10.
        else:
            ix=grid.t.to_numpy().searchsorted(tt,"right")-1
            s=grid.iloc[ix]
            valid=ix[0]>=0 and np.array_equal(s.t.to_numpy(),tt)
            seg=s.seg.to_numpy();bid=s.bid.to_numpy();ask=s.ask.to_numpy()
        ok=valid and seg[0]>=0 and np.all(seg==seg[0]) and np.all(np.isfinite(bid+ask)) and np.all(ask>bid)
        flips=sp=gross=np.nan
        if ok:
            mid=(bid+ask)/2;dz=np.diff(mid);nz=dz[abs(dz)>1e-8]
            flips=int(np.sum(nz[1:]*nz[:-1]<0))
            sp=int(np.count_nonzero(abs(np.diff(ask-bid))>1e-8));gross=np.sum(abs(dz))
            if r.known_prefix:
                assert np.ptp(mid)<=r.pre_midrange+1.e-6
                assert np.max(ask-bid)<=r.pre_max_spread+1.e-6
        rows.append(dict(time_ns=r.time_ns,last_observation=int(tt[-1]),flips_sec=flips,spread_changes_sec=sp,gross_sec=gross))
    return rows


def run():
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    data=pd.read_parquet(OUT/"macro_prediction_inputs.parquet")
    rows=[r for _,g in data.groupby("day") for r in daily(g)]
    features=pd.DataFrame(rows)
    f=data.merge(features,on="time_ns",validate="one_to_one")
    assert np.array_equal(f.available_until,f.last_observation)
    stats=[];forecasts=[]
    for cohort in ["two_clocks","matched"]:
        z,p,_=score_cohort(f,cohort,attribute=True);stats.append(z);forecasts.append(p)
    pd.concat(stats,ignore_index=True).to_csv(OUT/"macro_attribution_scores.csv",index=False)
    pd.concat(forecasts,ignore_index=True).to_parquet(OUT/"macro_attribution_predictions.parquet",index=False)
    features.to_parquet(OUT/"macro_flicker_features.parquet",index=False)
    (OUT/"macro_flicker_receipt.json").write_text(json.dumps(dict(times=len(f),known=int(f.flips_sec.notna().sum()),
        bounds_inside_100ms_spread_and_range=True,latest_observation_one_second_before=True)),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):run()
