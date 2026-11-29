"""Independent dimensional audit of original daily, session and published POI coordinates."""
import json

import numpy as np
import pandas as pd
from numba import njit

from experiments.sixhour_lab.legacy import SCRATCH
from experiments.sixhour_lab.legacy_gc import upstream
from .market import DEST,commands
from ..spot_minutes import CSV

OUT=DEST/"day_feature"
DAY=86_400_000
MIN=60_000


@njit
def raw_prefix(ts,high,low,close,indices):
    result=np.empty((len(indices),9),np.float64)
    prior_day=-1;hi=lo=ref=old_hi=old_lo=old_ref=np.nan
    dwell=0;gap=0;old_gap=0;j=0
    for i in range(len(ts)):
        d=ts[i]//DAY
        if d!=prior_day:
            old_hi,old_lo,old_ref=hi,lo,ref
            old_gap=gap
            hi=high[i];lo=low[i];ref=close[i];dwell=1;gap=0
            prior_day=d
        else:
            hi=max(hi,high[i]);lo=min(lo,low[i]);dwell+=1
            if ts[i-1]%DAY>=7*60*MIN and ts[i]%DAY<=21*60*MIN:
                gap=max(gap,(ts[i]-ts[i-1])//MIN-1)
        if i==indices[j]:
            result[j]=np.array([hi,lo,close[i]-ref,dwell,old_hi,old_lo,old_ref,ref,old_gap])
            j+=1
            if j==len(indices):break
    return result


def compare(name,got,expected):
    a=np.asarray(got,float);b=np.asarray(expected,float)
    valid=np.isfinite(a)&np.isfinite(b)
    difference=np.abs(a[valid]-b[valid])
    return dict(feature=name,sampled=len(a),joint_finite=valid.sum(),mask_disagreements=(np.isfinite(a)!=np.isfinite(b)).sum(),
        outside_float32_tolerance=np.sum(~np.isclose(a[valid],b[valid],rtol=2e-7,atol=2e-5)),
        max_absolute=difference.max() if len(difference) else np.nan)


def auxiliary(data,ids):
    root=SCRATCH/"market_repr_v1"
    result=[]
    fts=data.manifest["feature_names"]
    t=np.asarray(data.time[ids]);c=np.asarray(data.close[ids]);atr=np.asarray(data.atr[ids])
    weeks=pd.read_parquet(root/"map_index.parquet").sort_values("available_ms")
    zones=pd.read_parquet(root/"poi_versions.parquet")
    map_time=weeks.available_ms.to_numpy()
    snap=map_time[np.searchsorted(map_time,t,"right")-1]
    assert np.all(snap<=t)
    levels={cut:g[["low","high"]].to_numpy() for cut,g in zones.groupby("available_ms")}
    expected=np.full((len(t),6),np.nan)
    for i,(price,cut) in enumerate(zip(c,snap)):
        z=levels[cut];lo,hi=z.T
        below=np.flatnonzero(hi<price);above=np.flatnonzero(lo>price);inside=np.flatnonzero((lo<=price)&(hi>=price))
        best=(below[np.argmax(hi[below])] if len(below) else -1,
            above[np.argmin(lo[above])] if len(above) else -1,inside[np.argmin((hi-lo)[inside])] if len(inside) else -1)
        for j,k in enumerate(best):
            if k<0:continue
            expected[i,2*j]=(price-hi[k] if j==0 else lo[k]-price if j==1 else 0.)/atr[i]
            expected[i,2*j+1]=(hi[k]-lo[k])/atr[i]
    for j,kind in enumerate(("below","above","current")):
        for k,coord in enumerate(("distance","width")):
            name=f"poi_{kind}_{coord}_atr"
            result.append(compare(name,data.X[ids,fts.index(name)],expected[:,2*j+k]))
    session=pd.read_parquet(root/"session_tokens.parquet")
    sources=[("asia_"+label.lower(),session[session.session.eq(label)]) for label in ("SYDNEY","TOKYO")]
    sources.append(("asia_day",pd.read_parquet(root/"asia_day_tokens.parquet")))
    for label,p in sources:
        p=p.sort_values("available_ms")
        loc=p.available_ms.to_numpy().searchsorted(t,"right")-1
        assert (p.available_ms.to_numpy()[loc]<=t).all()
        for f in ("high","low","close","coverage","is_final","observed_minutes","source_last_ms","tokyo_complete","sydney_complete"):
            name=(f"{label}_{f}_distance_atr" if f in ("high","low","close") else f"{label}_{f}")
            if name not in fts:continue
            v=p[f].to_numpy()[loc]
            calc=(v-c)/atr if f in ("high","low","close") else (t-v)/MIN if f=="source_last_ms" else v
            result.append(compare(name,data.X[ids,fts.index(name)],calc))
    return result


def run():
    OUT.mkdir(exist_ok=True)
    data=upstream()
    raw=pd.read_csv(CSV,usecols=["timestamp_ms","high","low","close"])
    t=raw.timestamp_ms.to_numpy(np.int64)
    ix=np.asarray(data.source_row)
    assert np.all(t[ix]+MIN==data.time)
    np.testing.assert_allclose(raw.close.to_numpy()[ix],data.close,atol=1e-8,rtol=0)
    p=raw_prefix(t,raw.high.to_numpy(),raw.low.to_numpy(),raw.close.to_numpy(),ix)
    c=np.asarray(data.close);atr=np.asarray(data.atr)
    atr=np.where(atr>0,atr,np.nan);fts=data.manifest["feature_names"]
    old=data.X[:,fts.index("day_prefix_change_atr")]
    correct=p[:,2]/atr
    np.save(OUT/"correct_column.npy",correct.astype(np.float32),allow_pickle=False)
    cmd=commands("enriched_adaptive")
    locked=np.searchsorted(data.time,cmd.available_ms)
    cutoff=pd.Timestamp("2025-01-01",tz="UTC").value//1_000_000
    train=data.train_indices(cutoff)
    norm=json.loads((SCRATCH/"seed31_oneway0.1/normalizer.json").read_text())
    j=fts.index("day_prefix_change_atr")
    clip=np.clip(old[train],-10000,10000)
    assert abs(np.nanmean(clip,dtype=float)-norm["mean"][j])<1e-5
    fit=np.clip(correct[train],-10000,10000)
    (OUT/"scaling.json").write_text(json.dumps(dict(
        corrected_mean=np.nanmean(fit,dtype=float),corrected_std=np.nanstd(fit,dtype=float),
        old_mean=norm["mean"][j],old_std=norm["std"][j],column=j,train=int(len(train)),feature=fts[j]),indent=2))
    all_rows=np.arange(len(c))
    wfv=all_rows[(data.time>=cutoff)&data.valid&data.train_candidate]
    daily_specs=[("day_prefix_high_distance_atr",(p[:,0]-c)/atr),
        ("day_prefix_low_distance_atr",(p[:,1]-c)/atr),("day_prefix_minutes",p[:,3]),
        ("day_last_high_distance_atr",(p[:,4]-c)/atr),("day_last_low_distance_atr",(p[:,5]-c)/atr),
        ("day_last_reference_distance_atr",(p[:,6]-c)/atr),("day_prefix_present",np.isfinite(p[:,0])),
        ("day_last_complete_present",np.isfinite(p[:,4]))]
    checks=[];summary=[]
    actualday=t[ix]//DAY
    for label,ids in (("all_cache",all_rows),("training",train),("wfv",wfv),("dom4",locked)):
        checks.append(dict(scope=label,**compare("day_prefix_change_atr_against_negative_ref",old[ids],-p[ids,7]/atr[ids])))
        checks.append(dict(scope=label,**compare("day_prefix_change_atr_against_true_change",old[ids],correct[ids])))
        for name,b in daily_specs:checks.append(dict(scope=label,**compare(name,data.X[ids,fts.index(name)],b[ids])))
        f=correct[ids];b=old[ids];ok=np.isfinite(f)&np.isfinite(b)
        for nm,v in (("published",b),("true_change",f)):
            vv=v[np.isfinite(v)]
            summary.append(dict(scope=label,field=nm,n=len(ids),known=len(vv),p01=np.quantile(vv,.01),
                p25=np.quantile(vv,.25),median=np.median(vv),p75=np.quantile(vv,.75),p99=np.quantile(vv,.99),
                positive=(vv>0).sum(),negative=(vv<0).sum(),raw_outside_10000=(np.abs(vv)>10000).sum(),
                visible_dates=np.unique(actualday[ids]).size,
                previous_had_missing_30m_in_07_21=np.unique(actualday[ids[(p[ids,8]>=30)&np.isfinite(p[ids,4])]]).size))
    checks.extend(dict(scope="dom4",**r) for r in auxiliary(data,locked))
    pd.DataFrame(checks).to_csv(OUT/"coordinate_checks.csv",index=False)
    pd.DataFrame(summary).to_csv(OUT/"column_distribution.csv",index=False)
    pd.DataFrame(dict(available_ms=data.time[locked],old=old[locked],correct=correct[locked],
        first_close=p[locked,7],close=c[locked],atr=atr[locked],previous_utc_intraday_gap=p[locked,8])).to_parquet(
            OUT/"dom_columns.parquet",index=False,compression="zstd")


if __name__=="__main__":run()
