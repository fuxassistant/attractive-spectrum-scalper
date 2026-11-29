import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape,dates
from experiments.brick_risk_player.paths import LAT,NS
from experiments.small_take_player.inputs import RESULTS,HISTORY,is_sep
from .calendar import active_clocks,MIN,OFFSETS,session

OUT=RESULTS/"landmark_regimes"
GAP=15*NS


def observe(data,lo,hi,allow_reset=False):
    """Measure [lo,hi) including the change from the last quote strictly before lo."""
    raw,t,b,a,seg=data
    left=t.searchsorted(lo,"left")-1
    right=t.searchsorted(hi,"left")-1
    rl=raw.searchsorted(lo,"left")-1
    rr=raw.searchsorted(hi,"left")-1
    result=dict(supported=False,reset_start=False,fill_supported=False)
    ok=left>=0 and rl>=0 and lo-raw[rl]<=GAP and seg[left]>=0
    if not ok and allow_reset:
        start=max(0,t.searchsorted(lo))
        upper=t.searchsorted(lo+NS,"right")
        valid=np.flatnonzero(seg[start:upper]>=0)
        if len(valid):
            left=start+valid[0];ok=True;result["reset_start"]=True
    if not ok or right<left or rr<0 or hi-raw[rr]>GAP or seg[right]!=seg[left]:
        return result
    mid20=b[left:right+1]+a[left:right+1]
    spread0=(a[left]-b[left])/10
    width=float(np.ptp(mid20))/20
    dx=float(mid20[-1]-mid20[0])/20
    result.update(supported=True,range=width,range_bp=width*200000/mid20[0],dx=dx,ref=mid20[0]/20,
                  high=mid20.max()/20,low=mid20.min()/20,close=mid20[-1]/20,
                  efficiency=abs(dx)/max(.05,width),spread0=spread0,flat2=float(width<=2),
                  big8=np.nan,long4=np.nan,short4=np.nan,chop=np.nan)
    due=lo+LAT
    e=t.searchsorted(due,"right")-1; re=raw.searchsorted(due,"right")-1
    if e<left or re<0 or due-raw[re]>GAP or seg[e]!=seg[right] or e>right:
        return result
    long=b[e:right+1]-a[e]
    short=b[e]-a[e:right+1]
    def first_take(values):
        ix=np.flatnonzero((values>=40)|(values<=-20))
        return float(bool(len(ix)) and values[ix[0]]>=40)
    long_max=int(long.max());short_max=int(short.max())
    result.update(fill_supported=True,big8=float(max(long_max,short_max)>=80),
                  long4=first_take(long),short4=first_take(short),
                  chop=float(min(long_max,short_max)>=20 and abs(dx)<=.25*width),
                  long_mfe=long_max/10,short_mfe=short_max/10)
    return result


def day_grid(day):
    data=tape(day)
    origin=pd.Timestamp(day,tz="UTC").value
    starts=set(range(0,24*60,5))
    for stamp,_ in active_clocks(day):
        anchor=(stamp-origin)//MIN
        starts.update(anchor+k for k in OFFSETS)
    symbol="GCZ6" if is_sep(day) else HISTORY[day]["symbol"]
    rows=[]
    for minute in sorted(starts):
        if not 0<=minute<1440:continue
        lo=origin+minute*MIN
        for h in (5,15):
            if minute+h>1440:continue
            r=observe(data,lo,lo+h*MIN,allow_reset=minute==0)
            rows.append(dict(day=day,symbol=symbol,start=lo,minute=minute,h=h,**r))
    f=pd.DataFrame(rows)
    f["session"]=session(f.start.to_numpy(),day)
    dest=OUT/"days";dest.mkdir(parents=True,exist_ok=True)
    f.to_parquet(dest/(day+".parquet"),index=False,compression="zstd")
    return day


def load_grid():
    return pd.concat([pd.read_parquet(OUT/"days"/(d+".parquet")) for d in dates()],ignore_index=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=3);p.add_argument("--dates",nargs="+")
    args=p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for i,d in enumerate(pool.map(day_grid,args.dates or dates())):
            if i%20==0 or i==len(dates())-1:print(i+1,d,flush=True)
