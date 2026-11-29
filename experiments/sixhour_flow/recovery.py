"""Separate supplementary July 3 analysis from recovered native prints."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.adaptive_poi_route.build import catalog
from experiments.poi_route_risk.prepare import quotes,clock,build_clocks,trade_windows,CACHE
from experiments.poi_route_risk.build import observations
from experiments.small_take_player.inputs import ARCH,HISTORY
from .features import OUT,NS,FORWARD,per_day,panels
from .organizer import day_data
from .event_models import TIERS,read
from .models import encode,forecasts,partition
from .event_eval import scored,expand

DAY="2026-07-03"
R=OUT/"july03"


def market():
    d=R/"map"/DAY
    d.mkdir(exist_ok=True,parents=True)
    trfile=FORWARD/"inputs"/"prints"/(DAY+".parquet")
    tr=pd.read_parquet(trfile)
    meta=HISTORY[DAY];src=catalog()[DAY]
    assert src["symbol"]==meta["symbol"]=="GCQ6"
    assert (tr["size"]>0).all() and tr.ts_recv.is_monotonic_increasing
    t,b,a,seg,ep=quotes(meta)
    grid=np.arange(clock(DAY,"00:00","UTC"),clock(DAY,"17:00","America/New_York")+NS,NS)
    i=np.maximum(t.searchsorted(grid,"right")-1,0)
    good=(t[i]<=grid)&(grid-t[i]<=15*NS)&(seg[i]>=0)
    s=pd.DataFrame(dict(t=grid,seg=np.where(good,seg[i],-1),bid=np.where(good,b[i]/NS,np.nan),ask=np.where(good,a[i]/NS,np.nan)))
    ft=pd.read_parquet(ARCH/"features"/meta["key"]/"features.parquet",columns=["available_ns","entry_allowed","epoch"])
    f=ft.available_ns.to_numpy();j=np.maximum(f.searchsorted(grid,"right")-1,0)
    london=clock(DAY,"08:00","Europe/London")
    s["entry"]=good&(grid>=london)&(f[j]<=grid)&(grid-f[j]<=5*NS)&ft.entry_allowed.to_numpy()[j]&(ft.epoch.to_numpy()[j]==ep[i])
    for key,value in trade_windows(tr.ts_recv.to_numpy(),tr.price.to_numpy(),tr["size"].to_numpy(),grid,london).items():s[key]=value
    end=t.searchsorted(grid[-1],"right")
    br,zone=build_clocks(t[:end],b[:end],a[:end],seg[:end])
    for name,frame in (("seconds",s),("bricks",br),("zones",zone)):
        frame.to_parquet(d/(name+".parquet"),index=False,compression="zstd")
    day_data(DAY,src,dest=R/"events.parquet",market_folder=d,trade=trfile)
    orig=panels()
    ret=orig[(orig.date==DAY)&orig.uid.str.startswith("return/")]
    rf=pd.DataFrame(per_day(ret,directory=d,source=trfile))
    rf.to_parquet(R/"return_features.parquet",index=False)
    routes,_,info=observations(dict(date=DAY,symbol=src["symbol"],previous="2026-07-02"),cache=R/"map",previous_cache=CACHE)
    pd.DataFrame(routes).to_parquet(R/"routes.parquet",index=False)
    events=pd.read_parquet(R/"events.parquet")
    stats=dict(date=DAY,symbol=src["symbol"],capture=meta["key"],trades=len(tr),contracts=int(tr["size"].sum()),
               quote_updates=len(t),supported_seconds=int(good.sum()),entry_seconds=int(s.entry.sum()),
               first_entry_utc=str(pd.to_datetime(s.loc[s.entry,"t"].min(),utc=True)),
               last_entry_utc=str(pd.to_datetime(s.loc[s.entry,"t"].max(),utc=True)),
               return_origins=len(ret),return_origins_with_600s_flow=int(rf.f600_volume.notna().sum()),
               renko_events=len(events),quarter_hour=info,route_alternatives=len(routes))
    (R/"coverage.json").write_text(json.dumps(stats,indent=2,default=lambda x:x.item()),encoding="utf8")


def accounts():
    f=pd.concat([read(),pd.read_parquet(R/"events.parquet")]).sort_values("decision_ns").reset_index(drop=True)
    x=encode(f,TIERS["full"])
    f["split"]=f.date.map(partition)
    stats=[]
    for arm in ("fixed","runner"):
        pr=[]
        for s in ("with","against"):
            y=np.clip(f[f"y_{s}_{arm}_100_cash"].to_numpy(),-25,25)
            pr.append(forecasts(x,f,y)[:,1])
        test=f.split!="train";g=f[test]
        a,b=[v[test] for v in pr]
        d,tr=scored(g,a>=b,arm,100,np.maximum(a,b),sorted(g.date.unique()))
        rr,_=expand(d,tr,dict(model="full",fit="day",arm=arm,lat=100,control="with_july3"))
        stats.extend(rr)
        d[d.date==DAY].assign(arm=arm).to_csv(R/(arm+"_day.csv"),index=False)
    pd.DataFrame(stats).to_csv(R/"sensitivity.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        market()
        accounts()
