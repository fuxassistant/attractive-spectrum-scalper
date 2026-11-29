"""Measure remaining executable reach for a fresh entry after a clock, with matched horizons."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import dates,tape
from .native import OUT,observe,NS
from .calendar import active_clocks,MIN
from .events import periods
from experiments.brick_risk_player.learn import split


def one_day(day):
    data=tape(day);rows=[]
    midnight=pd.Timestamp(day,tz="UTC").value
    for t,names in active_clocks(day):
        for sec in (-120,-60,0,30,60,120,180,240):
            s=t+sec*NS
            if s<midnight:continue
            a=observe(data,s,s+MIN,s==midnight)
            b=observe(data,s,s+5*MIN,s==midnight)
            c=observe(data,s,t+5*MIN,s==midnight) if sec>=0 else {}
            for name in names:
                rows.append(dict(day=day,clock=name,delay_s=sec,range1=a.get("range",np.nan),
                    big8_1=a.get("big8",np.nan),big8_next5=b.get("big8",np.nan),
                    big8_to_end=c.get("big8",np.nan),range_next5=b.get("range",np.nan)))
    return pd.DataFrame(rows)


def main():
    with ProcessPoolExecutor(3) as pool:
        raw=pd.concat(list(pool.map(one_day,dates())),ignore_index=True)
    raw["part"]=split(raw.day)
    raw.to_parquet(OUT/"delayed_entries.parquet",index=False)
    summary=[]
    for part,g in periods(raw):
        for name,f in g.groupby("clock"):
            baseline=f[f.delay_s.eq(0)][["day","big8_to_end","big8_next5"]].rename(
                columns={"big8_to_end":"at_anchor","big8_next5":"base_next5"})
            for seconds,trial in f.groupby("delay_s"):
                v=trial.merge(baseline,on="day")
                complete=v.dropna(subset=["at_anchor","big8_to_end","big8_next5"])
                summary.append(dict(part=part,clock=name,delay_s=seconds,n1=v.range1.count(),range1=v.range1.mean(),
                     n5=v.big8_next5.count(),next5=v.big8_next5.mean(),n_paired=len(complete),
                     start5_paired=complete.at_anchor.mean(),remaining5_paired=complete.big8_to_end.mean(),
                     rolling5_paired=complete.big8_next5.mean()))
    pd.DataFrame(summary).to_csv(OUT/"delay_profile.csv",index=False)


if __name__=="__main__":main()
