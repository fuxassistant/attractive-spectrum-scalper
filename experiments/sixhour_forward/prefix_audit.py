"""Real archived decision-time truncation and explicit export of model-visible features."""
import hashlib
import json

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at,NS
from .gc_scale import DEST,histograms,vol_band,candidates,trigger
from .m1_teacher import MICRO,features

COLS=["id","day","scale","symbol","bank","clock","kind","center","side","signal","deadline","remain","minutes",
      "peak","unit","available_vol","spread","geometry","distance_time","wide","strict"]


def check(row):
    origin=int(row.id.split("_")[1]);sense=int(row.id.rsplit("_",1)[-1]);day=row.day
    raw,t,b,a,seg=tape(day)
    iend=t.searchsorted(row.signal,"right")
    cutoff=(raw[:raw.searchsorted(row.signal,"right")],t[:iend],b[:iend],a[:iend],seg[:iend])
    raw,t,b,a,seg=cutoff;mid=b+a
    i=index_at(raw,t,seg,origin)
    assert i>=0 and raw[-1]<=row.signal and t[-1]<=row.signal
    hist=histograms(day,cutoff,row.symbol)
    visible=hist[hist.published<=origin].reset_index(drop=True)
    stored=pd.read_parquet(DEST/"hist"/(day+".parquet")).query("published<=@origin").reset_index(drop=True)
    pd.testing.assert_frame_equal(visible,stored)
    monday=pd.Timestamp(day)-pd.Timedelta(days=pd.Timestamp(day).weekday()+7)
    prior=[pd.read_parquet(p) for p in sorted((DEST/"hist").glob("*.parquet")) if str(monday.date())<=p.stem<day]
    all_hist=pd.concat([*prior,visible],ignore_index=True)
    history={}
    for bank in ("clock","shift"):
        h=all_hist[(all_hist.bank==bank)&(all_hist.symbol==row.symbol)]
        history[bank]=[(stamp,row.symbol,g.mid20.to_numpy(),g.duration.to_numpy()) for stamp,g in h.groupby("published")]
    step=vol_band(cutoff,mid,origin)
    assert step/10.==row.unit
    valid=[(c,k) for bank,s,c,k in candidates(history,row.symbol,origin,mid[i],step) if bank==row.bank and s==sense]
    assert len(valid)==1
    center,kind=valid[0]
    j,sign,peak=trigger(t,mid,seg,i,len(t),origin,center,step,sense)
    assert j>=0 and max(t[j],origin)==row.signal
    assert center/20.==row.center and kind==row.kind and sign==-row.side
    np.testing.assert_allclose([peak/(2*step),row.side*(center-mid[j])/(2*step)-.5,(a[j]-b[j])/10.],
                               [row.peak,row.remain,row.spread],rtol=0,atol=1e-9)
    last=row.signal//(60*NS)-1
    values=[]
    for minute in range(last-30,last+1):
        q=index_at(raw,t,seg,minute*60*NS)
        z=index_at(raw,t,seg,(minute+1)*60*NS-1)
        if q<0 or z<0 or seg[q]!=seg[z]:values.append((np.nan,)*4)
        else:
            m=mid[q:z+1]/20.
            values.append((m[0],m.max(),m.min(),m[-1]))
    actual=features(np.array(values),row.side,row.unit)
    return dict(id=row.id,day=day,signal=int(row.signal),prefix_native_quotes=len(raw),
                actual_last_quote=int(raw[-1]),visible_current_histogram_rows=len(visible),
                confirmed_unit=row.unit,**actual)


def run():
    f=pd.read_parquet(DEST/"scores.parquet")
    f[COLS].to_parquet(DEST/"decision_features.parquet",index=False,compression="zstd")
    selected=json.loads((DEST/"visual/prefix_cases.json").read_text())["cases"]
    g=f.query("scale=='prior_median_range' and bank=='clock'").sort_values(["day","signal","id"])
    september=g[g.day>"2026-09-01"]
    ids=[r["id"] for r in selected]+september.groupby("day").first().iloc[[0,2,4,8,12]].id.to_list()
    feature_dir=DEST/"m1_teacher/gc_minute_features.parquet"
    stored=pd.read_parquet(feature_dir).set_index("id")
    rows=[]
    for r in g[g.id.isin(ids)].itertuples():
        item=check(r)
        np.testing.assert_allclose([item[k] for k in MICRO],stored.loc[r.id,MICRO].to_numpy(float),
                                   rtol=0,atol=1e-8,equal_nan=True)
        rows.append({k:v for k,v in item.items() if k not in MICRO})
    assert len(rows)==len(ids)==9
    with (DEST/"decision_features.parquet").open("rb") as stream:sha=hashlib.file_digest(stream,"sha256").hexdigest()
    receipt=dict(cases=rows,verified_items=["published histogram","chosen level, side and kind","first causal signal",
        "origin volatility unit","risk geometry","spread","ten fully closed native-minute features"],
                  decision_columns=COLS,feature_sha256=sha)
    (DEST/"prefix_audit.json").write_text(json.dumps(receipt,indent=2))


if __name__=="__main__":run()
