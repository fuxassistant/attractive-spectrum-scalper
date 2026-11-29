"""Independent uncompressed, vectorized native-book audit of GRU exit protection."""
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .gru_management import ROOT,ARMS,LAT,NS


def verify():
    f=pd.read_parquet(ROOT/'paths.parquet');keys=[];rng=np.random.default_rng(20261129)
    for part in [f[f.day<'2026-04-01'],f[f.day.between('2026-04-01','2026-05-31')],f[f.day.between('2026-06-01','2026-09-01')],f[f.day>'2026-09-01']]:
        keys.extend(rng.choice(sorted(part.day.unique()),2,replace=False))
    records=[]
    for day in keys:
        q=book(day);clock=q.available_ns.to_numpy();b=q.bid_nano.to_numpy()/1e9;a=q.ask_nano.to_numpy()/1e9
        valid=q.valid.to_numpy()&(b>0)&(a>b)&(q.bid_size.to_numpy()>0)&(q.ask_size.to_numpy()>0);ep=q.epoch.to_numpy()
        reset=np.r_[True,(np.diff(clock)>15*NS)|(np.diff(ep)!=0)|(valid[1:]!=valid[:-1])];seg=np.where(valid,np.cumsum(reset),-1)
        def at(ns):
            j=clock.searchsorted(ns,'right')-1
            return j if 0<=j<len(clock) and clock[-1]>=ns and ns-clock[j]<=15*NS and valid[j] else -1
        for r in f[f.day.eq(day)].itertuples():
            j=at(r.entry); assert j>=0
            bookpx=b if r.side==1 else a;end=clock.searchsorted(r.parent_signal)
            stamps=np.maximum(clock[j:end],r.entry);liq=r.side*(bookpx[j:end]-r.entry_px);segments=seg[j:end]
            stop=np.flatnonzero(segments!=seg[j]);until=stop[0] if len(stop) else len(liq);liq=liq[:until];stamps=stamps[:until]
            if np.isfinite(r.scale):
                hist=clock.searchsorted(r.entry-np.arange(300,-1,-1)*NS,'right')-1
                prices=(b[hist]+a[hist])/2.;vol=max(.1,2*(a[j]-b[j]),np.median([np.ptp(prices[k:k+61]) for k in range(0,300,60)]))
                assert np.isclose(vol,r.scale)
            th=[np.nan,2.,2*r.scale,r.poi_dist,r.poi_dist if np.isfinite(r.scale) else np.nan,r.shift_dist if np.isfinite(r.scale) else np.nan]
            distances=[np.inf,1.,r.scale,np.inf,r.scale,r.scale]
            for name,barrier,gap in zip(ARMS,th,distances):
                hits=np.flatnonzero(liq>=barrier-1e-8);early=False;active=int(stamps[hits[0]]) if len(hits) else -1
                assert getattr(r,name+'_active')==active,(day,r.entry,name)
                if len(hits):
                    start=hits[0];floor=np.maximum(0.,np.maximum.accumulate(liq)[start:-1]-gap)
                    below=np.flatnonzero(liq[start+1:]<=floor+1e-8)
                    if len(below):
                        triggered=int(stamps[start+1+below[0]]);finish=at(triggered+LAT);early=True
                        cash=r.side*(bookpx[finish]-r.entry_px) if finish>=j and seg[finish]==seg[j] else np.nan
                        assert triggered==getattr(r,name+'_trigger') and triggered+LAT==getattr(r,name+'_end')
                        assert np.isclose(cash,getattr(r,name),equal_nan=True)
                if not early:
                    at_end=at(r.parent_exit) if r.parent_exit>=0 else -1
                    exp=r.parent_cash if at_end>=j and (not np.isfinite(barrier) or (seg[at_end]==seg[j] and not len(stop))) else np.nan
                    assert np.isclose(exp,getattr(r,name),equal_nan=True),(day,name,r.entry,exp,getattr(r,name))
                records.append(dict(day=day,entry=r.entry,arm=name,early=early,active=active>=0))
    detail=pd.DataFrame(records);detail.to_csv(ROOT/'audit_rows.csv',index=False)
    (ROOT/'native_audit.json').write_text(json.dumps(dict(dates=sorted(keys),entries=detail.entry.nunique(),arms=len(detail),
        early=int(detail.early.sum()),active=int(detail.active.sum()),trigger_or_price_errors=0),indent=2))


if __name__=='__main__':verify()
