"""Independently price both barriers on unchanged native publications, including timers."""
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .gru_initial import BASE,ROOT,ARMS,NS,LAT


def run():
    f=pd.read_parquet(BASE/'paths.parquet');arms=pd.read_parquet(ROOT/'paths.parquet')
    f=f.merge(arms,on=['day','entry','side','scale','parent'],validate='one_to_one')
    dates=json.loads((BASE/'native_audit.json').read_text())['dates'];records=[]
    for day in dates:
        q=book(day);t=q.available_ns.to_numpy();b=q.bid_nano.to_numpy()/1e9;a=q.ask_nano.to_numpy()/1e9
        good=q.valid.to_numpy()&(b>0)&(a>b)&q.bid_size.gt(0).to_numpy()&q.ask_size.gt(0).to_numpy()
        epoch=q.epoch.to_numpy();split=np.r_[True,(np.diff(t)>15*NS)|(np.diff(epoch)!=0)|(good[:-1]!=good[1:])]
        seg=np.where(good,np.cumsum(split),-1)
        def index(at):
            i=t.searchsorted(at,'right')-1
            return i if i>=0 and t[-1]>=at and at-t[i]<=15*NS and seg[i]>=0 else -1
        for r in f[f.day.eq(day)].itertuples():
            home=index(r.entry);assert home>=0
            prices=b if r.side==1 else a;clock=np.maximum(r.entry,t[home:t.searchsorted(r.parent_signal)])
            liq=r.side*(prices[home:home+len(clock)]-r.entry_px)
            cut=np.flatnonzero(seg[home:home+len(clock)]!=seg[home]);u=cut[0] if len(cut) else len(liq)
            liq=liq[:u];clock=clock[:u];fav=np.flatnonzero(liq>=2*r.scale-1e-8);first=fav[0] if len(fav) else u
            bounds=(4,r.scale,2*r.scale,4*r.scale,r.rear_risk,r.rear_risk,r.shift_risk)
            for arm,bar in zip(ARMS,bounds):
                why=0;value=r.parent;signal=-1
                if np.isfinite(r.scale+bar):
                    bad=liq[:first]<=-bar+1e-8
                    if arm.endswith('5'):
                        # Distinct contiguous islands. Starting above the edge resets the timer.
                        starts=np.flatnonzero(bad & ~np.r_[False,bad[:-1]]) if len(bad) else []
                        ends=np.flatnonzero(bad & ~np.r_[bad[1:],False]) if len(bad) else []
                        runs=[(s,e) for s,e in zip(starts,ends) if clock[e]-clock[s]>=5*NS]
                        cross=clock.searchsorted(clock[runs[0][0]]+5*NS) if runs else -1
                    else:
                        crosses=np.flatnonzero(bad);cross=crosses[0] if len(crosses) else -1
                    if cross>=0:
                        signal=int(clock[cross]);j=index(signal+LAT)
                        why=2 if j>=home and seg[j]==seg[home] else -1
                        value=r.side*(prices[j]-r.entry_px) if why==2 else np.nan
                    elif len(fav):why=1;signal=int(clock[first])
                    else:
                        j=index(r.parent_exit)
                        if len(cut) or j<home or seg[j]!=seg[home]:why=-1;value=np.nan
                assert why==getattr(r,arm+'_why') and np.isclose(value,getattr(r,arm),atol=1e-7,equal_nan=True),(day,r.entry,arm,why,value)
                if signal>=0:assert signal==getattr(r,arm+'_signal')
                records.append(dict(day=day,entry=r.entry,arm=arm,reason=why))
    rows=pd.DataFrame(records);rows.to_csv(ROOT/'raw_checks.csv',index=False)
    (ROOT/'raw_checks.json').write_text(json.dumps(dict(dates=dates,positions=rows.entry.nunique(),comparisons=len(rows),early=int(rows.reason.eq(2).sum()),
        five_second_closes=int((rows.arm.str.endswith('5')&rows.reason.eq(2)).sum()),errors=0),indent=2))


if __name__=='__main__':run()
