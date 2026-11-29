"""Independent directional replication at nominal local clocks on closed spot M1 bars."""
import numpy as np
import pandas as pd
from experiments.amplitude_trailing_v1.spot_bars import SOURCE,years
from experiments.amplitude_trailing_v1.spot_event_study import CLOCKS
from .native import OUT


def main():
    frames=[]
    for year,f in years(SOURCE,2012,2026):
        times=f.timestamp_ms.to_numpy()//60000
        first=times[0]//1440*1440
        bars=np.full((int(times[-1]-first+1),4),np.nan)
        bars[times-first]=f[["open","high","low","close"]]
        days=pd.date_range(f"{year}-01-01",f"{year}-12-31",freq="B")
        for name,tz,minute in CLOCKS:
            ns=(days+pd.Timedelta(minutes=minute)).tz_localize(tz).tz_convert("UTC").as_unit("ns").asi8
            for shift in (-30,0,5,30):
                t=ns//(60000*10**6)+shift-first
                ix=np.flatnonzero((t>=5)&(t+15<=len(bars)))
                t=t[ix]
                past=bars[t[:,None]+np.arange(-5,0)]
                future=bars[t[:,None]+np.arange(15)]
                valid=np.isfinite(past).all(axis=(1,2))&np.isfinite(future).all(axis=(1,2))
                old=past[:,0,0];base=past[:,-1,3]
                before=base-old
                width=past[:,:,1].max(axis=1)-past[:,:,2].min(axis=1)
                strong=(abs(before)>=.00025*old)&(abs(before)>=.5*width)
                move=(future[:,-1,3]-base)/base*10000*np.sign(before)
                mask=valid&strong
                frames.append(pd.DataFrame(dict(date=days[ix[mask]].strftime("%Y-%m-%d"),clock=name,shift=shift,
                    direction=np.sign(before[mask]),signed15_bp=move[mask],win=move[mask]>0,tie=move[mask]==0)))
    frame=pd.concat(frames,ignore_index=True)
    frame["era"]=np.where(frame.date<"2023","2012–22","2023–25")
    rows=[]
    for (era,clock,shift),g in frame.groupby(["era","clock","shift"]):
        nonzero=g[~g.tie]
        monthly=nonzero.groupby(nonzero.date.str[:7]).win.agg(["sum","count"]).to_numpy()
        rng=np.random.default_rng(32439)
        s=monthly[rng.integers(0,len(monthly),(4000,len(monthly)))].sum(axis=1)
        ci=np.quantile(s[:,0]/s[:,1],[.025,.975])
        rows.append(dict(era=era,clock=clock,shift=shift,n=len(g),ties=g.tie.sum(),wins=nonzero.win.sum(),
                         continuation=nonzero.win.mean(),mean_signed15_bp=g.signed15_bp.mean(),
                         month_lo=ci[0],month_hi=ci[1]))
    pd.DataFrame(rows).to_csv(OUT/"spot_trend_15m.csv",index=False)


if __name__=="__main__":main()
