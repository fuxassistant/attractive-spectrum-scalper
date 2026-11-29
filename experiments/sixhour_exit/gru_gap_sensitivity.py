"""Differentiate explicit invalidation/reset from receive-clock silence; retain unknown bounds."""
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .gru_management import ROOT,ARMS,NS,LAT,protect
from .gru_management_scores import sum_complete,weekly


def quotes(q,tol):
    t,bb,aa,ep=[q[c].to_numpy() for c in ['available_ns','bid_nano','ask_nano','epoch']]
    valid=q.valid.to_numpy()&(bb>0)&(aa>bb)&q.bid_size.gt(0).to_numpy()&q.ask_size.gt(0).to_numpy()
    begin=np.r_[True,(np.diff(t)>tol*NS)|(np.diff(ep)!=0)|(valid[1:]!=valid[:-1])];seg=np.where(valid,begin.cumsum(),-1).astype('int32')
    cut=begin|np.r_[begin[1:],True]|np.r_[True,(np.diff(bb)!=0)|(np.diff(aa)!=0)|(np.diff(t//NS)!=0)]
    return t,t[cut],(bb[cut]//LAT).astype('int32'),(aa[cut]//LAT).astype('int32'),seg[cut]


def one(pair):
    day,f=pair;q=book(day);out=[]
    for tol in (15,60,300):
        data=quotes(q,tol)
        for r in f.itertuples():
            th=[np.nan,2.,2*r.scale,r.poi_dist,r.poi_dist if np.isfinite(r.scale) else np.nan,r.shift_dist if np.isfinite(r.scale) else np.nan]
            gaps=[np.inf,1.,r.scale,np.inf,r.scale,r.scale];rec=dict(day=day,entry=r.entry,tolerance=tol)
            for name,dist,w in zip(ARMS,th,gaps):
                cash,end,signal,active,reason,high,low=protect(data,r.entry,r.parent_signal,r.parent_exit,r.side,r.entry_px,dist,w)
                if tol==15:
                    assert np.isclose(cash,getattr(r,name),equal_nan=True) and end==getattr(r,name+'_end') and reason==getattr(r,name+'_reason')
                rec[name]=cash
            out.append(rec)
    return out


def bounds(v):
    if len(v)==0:return np.nan,np.nan
    return v.fillna(-np.inf).median(),v.fillna(np.inf).median()


def run():
    f=pd.read_parquet(ROOT/'paths.parquet');cal=pd.read_csv(ROOT/'calendar.csv').set_index('day');dst=ROOT/'gaps';dst.mkdir(exist_ok=True)
    rows=pd.DataFrame([r for pair in f.groupby('day') for r in one(pair)])
    rows.to_parquet(dst/'paths.parquet',index=False);out=[]
    for tol,g in rows.groupby('tolerance'):
        d=g.groupby('day')[list(ARMS)].agg(sum_complete).reindex(cal.index);d.loc[~d.index.isin(f.day)]=0.;d=d.where(cal.parent_known,np.nan)
        for label,z in [('all',d),('late',d[d.index>='2026-06-01'])]:
            w=weekly(z);common=w.dropna();matched_days=z.dropna()
            for arm in ARMS:
                v=w[arm];lo,hi=bounds(v);delta=v-w.parent;dlo,dhi=bounds(delta)
                out.append(dict(period=label,tolerance=tol,arm=arm,known_days=z[arm].count(),known_weeks=v.count(),calendar=len(w),
                        known_median=v.median(),unknown_lower=lo,unknown_upper=hi,paired_lower=dlo,paired_upper=dhi,
                        common_weeks=len(common),common_median=common[arm].median(),common_days=len(matched_days),common_cash=matched_days[arm].sum()))
    pd.DataFrame(out).to_csv(dst/'bounds.csv',index=False)
    (dst/'verification.json').write_text(json.dumps(dict(native15_prices_time_reasons_checked=len(f)*len(ARMS),all_equal=True,
                  max_assumed_silence_seconds=[15,60,300],keeps_reset_and_invalid=True,prior_entry_scale_fixed=True),indent=2))


if __name__=='__main__':run()
