"""Verified lower bounds on news amplitude when the book briefly loses two-sided support."""
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import asof,dates,tape
from experiments.brick_risk_player.learn import split
from experiments.brick_risk_player.paths import LAT,NS
from .calendar import active_clocks,MACRO,MIN
from .native import observe,OUT


def main():
    rows=[]
    for day in dates():
        events=[(s,n) for s,bundle in active_clocks(day) for n in bundle if n in MACRO]
        if not events:continue
        data=tape(day)
        raw,t,b,a,seg=data
        for stamp,name in events:
            for k in (-5,0,5):
                s=stamp+k*MIN;end=s+5*MIN
                cur=observe(data,s,end)
                prior=asof(raw,t,seg,s-1)
                first=prior if prior>=0 else t.searchsorted(s,"left")
                last=t.searchsorted(end,"left")
                supported=seg[first:last]>=0
                mids=(b[first:last]+a[first:last])[supported]
                m=asof(raw,t,seg,s);entry=asof(raw,t,seg,s+LAT)
                hit=np.nan
                if m>=0 and entry>=m and seg[m]==seg[entry]:
                    valid=seg[entry:last]>=0
                    if valid.any():
                        best=max((b[entry:last][valid]-a[entry]).max(),(b[entry]-a[entry:last][valid]).max())
                        if best>=80:hit=1.
                        elif cur["supported"]:hit=0.
                q=dict(day=day,clock=name,offset=k,full=cur["supported"],known_8=hit,
                       observed_range_lower=np.ptp(mids)/20 if len(mids)>1 else np.nan)
                rows.append(q)
    f=pd.DataFrame(rows);f["part"]=split(f.day)
    f.to_csv(OUT/"news_observed_bounds.csv",index=False)


if __name__=="__main__":main()
