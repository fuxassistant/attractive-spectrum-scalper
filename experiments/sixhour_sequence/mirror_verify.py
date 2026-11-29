"""Independent closure-price, maturity and censored physical-order checks for the mirror."""
import json

import numpy as np
import pandas as pd
from .dataset import OUT
from .mirror_dataset import memory_for
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at


def run():
    f=pd.read_parquet(OUT/"mirror_paths.parquet")
    v=pd.read_parquet(OUT/"mirror_first.parquet")
    assert f.id.is_unique and set(f.id)==set(v.id)
    np.testing.assert_allclose(f.center-f.mid,f.mid-f.mirror_center,atol=1e-9)
    np.testing.assert_allclose((f.center-f.mid)*f.side-.5,f.remain,atol=1e-9)
    rng=np.random.default_rng(23409)
    chose=rng.choice(f.day.unique(),16,replace=False)
    n=0
    for day,g in f[f.day.isin(chose)].groupby("day"):
        raw,t,b,a,seg=tape(day)
        for r in g.itertuples():
            for side,pref in [(r.side,""),(-r.side,"away_")]:
                i=index_at(raw,t,seg,r.signal+LAT)
                for cap in ["4","8","_inf"]:
                    end=getattr(r,pref+"end"+cap);net=getattr(r,pref+"pnl"+cap)
                    if not np.isfinite(net):continue
                    j=index_at(raw,t,seg,end)
                    assert 0<=i<=j and seg[i]==seg[j]
                    expected=(b[j]-a[i])/10 if side==1 else (b[i]-a[j])/10
                    np.testing.assert_allclose(net,expected,atol=1e-7)
                    n+=1
    prev=None;verified=0
    for day,g in f.groupby("day",sort=False):
        days=[day]
        if prev and g.symbol.iat[0]==prev[1] and (pd.Timestamp(day)-pd.Timestamp(prev[0])).days<=4:days.append(prev[0])
        hist=f[f.day.isin(days)]
        r=next(g.itertuples())
        untouched=memory_for(r,hist)
        poison=hist.copy()
        # Hold publication clocks fixed and change every unreleased cash value dramatically.
        poison.loc[(poison.end4>=r.signal)|poison.pnl4.isna(),"pnl4"]=np.where(
            poison.loc[(poison.end4>=r.signal)|poison.pnl4.isna(),"pnl4"].notna(),9e9,np.nan)
        poison.loc[(poison.pair_pub>=r.signal)|(poison.pair_pub<0),"away_pnl4"]=-9e9
        alternate=memory_for(r,poison)
        for key in untouched:np.testing.assert_allclose(alternate[key],untouched[key],equal_nan=True)
        verified+=1;prev=day,g.symbol.iat[0]
    folds=pd.read_csv(OUT/"mirror_folds.csv")
    assert (folds.newest<folds.first_day).all() and (folds.mature_ns<folds.first_signal_ns).all()
    out=dict(candidates=len(f),center_distance_exact=len(f),native_fills_checked=n,raw_days_checked=len(chose),
             shadow_poisoned_dates=verified,folds=len(folds),additional_commission=0,
             physical_first=v.physical_first.value_counts().to_dict())
    (OUT/"mirror_verification.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(out,flush=True)


if __name__=="__main__":run()
