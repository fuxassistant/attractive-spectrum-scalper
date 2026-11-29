"""Point-in-time scenario bank on XAUUSD minute OHLC. This is a bar-price proxy."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from .weekly import OUT

DEST=OUT/"minute"
CSV=Path(__file__).resolve().parents[2]/"data/raw/ctrader/OHLC/xauusd_m1_full.csv"
BANKS=("dwell","asia","old_close")
TOKENS=("move","range","body_eff","tick_relative","close_to_zone","local_dense_to_zone","concentration","flips")


@njit
def outcome(t,v,i,deadline,side,target,risk):
    entry=v[i,0]
    stop=entry-side*risk
    # If opening gap has already consumed the entire move, the pending idea expires.
    if side*(target-entry)<=0:
        return 5,0.,0.,t[i]
    now=t[i]
    j=i
    while now<deadline:
        if j>=len(t) or t[j]!=now:
            return 0,np.nan,np.nan,-1
        o,h,l,c=v[j,:4]
        d=side*(o-entry)
        if side*(o-target)>=0 or side*(o-stop)<=0:
            return (1 if side*(o-target)>=0 else 2),d,d,now
        take=(h>=target if side>0 else l<=target)
        lose=(l<=stop if side>0 else h>=stop)
        if lose and take:
            return 4,-risk,side*(target-entry),now+1
        if take:
            return 1,side*(target-entry),side*(target-entry),now+1
        if lose:
            return 2,-risk,-risk,now+1
        now+=1
        j+=1
    d=side*(v[j-1,3]-entry)
    return 3,d,d,deadline


@njit
def mode_center(prices,width):
    cells=np.floor(prices/width+.5).astype(np.int64)
    low=cells.min()
    counts=np.bincount(cells-low)
    best=counts.argmax()
    return (best+low)*width,counts[best]/len(prices)


@njit
def make_tokens(v,i,anchor,side,risk,width):
    block=np.zeros((8,8),np.float32)
    avg_ticks=max(1.,v[i-120:i,4].sum()/8)
    for j in range(8):
        x=v[i-120+15*j:i-105+15*j]
        c=x[:,3]
        move=side*(c[-1]-x[0,0])
        ran=x[:,1].max()-x[:,2].min()
        dense,conc=mode_center(c,width)
        changes=c[1:]-c[:-1]
        steps=changes[changes!=0]
        flip=(steps[1:]*steps[:-1]<0).sum()
        block[j]=np.array([move/risk,ran/risk,move/max(.001,ran),
            np.log((1+x[:,4].sum())/(1+avg_ticks)),side*(c[-1]-anchor)/risk,
            side*(dense-anchor)/risk,conc,flip/14.])
    return block


def load_minutes():
    columns=["timestamp_ms","open","high","low","close","tick_volume"]
    f=pd.read_csv(CSV,usecols=columns)
    t=f.timestamp_ms.to_numpy()//60000
    v=np.ascontiguousarray(f[columns[1:]].to_numpy(dtype=float))
    assert (np.diff(t)>0).all() and np.isfinite(v).all()
    return t,v


def calclock(day,hm,tz):
    return pd.Timestamp(day+" "+hm,tz=tz).value//60_000_000_000


def day_rows(t,v,day):
    lo=calclock(day,"08:00","Europe/London")
    overlap=calclock(day,"08:20","America/New_York")
    london_end=calclock(day,"16:00","Europe/London")
    close=calclock(day,"16:00","America/New_York")
    midnight=calclock(day,"00:00","UTC")
    a,b=t.searchsorted([midnight,lo])
    # A session extreme is admitted only if every designated minute was observed.
    overnight=(v[a:b,2].min(),v[a:b,1].max()) if b-a==lo-midnight and b>a else ()
    for stamp in range(lo,close,15):
        i=t.searchsorted(stamp)
        if i<120 or i>=len(t) or t[i]!=stamp or t[i-120]!=stamp-120: continue
        window=v[i-120:i].reshape(8,15,5)
        risk=max(.50,np.median(window[:,:,1].max(axis=1)-window[:,:,2].min(axis=1)))
        width=max(.10,.25*risk)
        center,fraction=mode_center(v[i-60:i,3],width)
        price=v[i-1,3]
        earlier=v[i-16,3]
        stage=0 if stamp<overlap else (1 if stamp<london_end else 2)
        end=(overlap,london_end,close)[stage]
        for source,levels in enumerate(((center,),overnight,(earlier,))):
            valid=[p for p in levels if .75<=abs(p-price)/risk<=3.5]
            if not valid: continue
            anchor=min(valid,key=lambda p:abs(p-price))
            side=1 if anchor>price else -1
            distance=abs(anchor-price)
            room=distance-.25*risk
            row=dict(day=day,bank=BANKS[source],minute=int(stamp),phase=stage,deadline=int(end),
                side=side,room=room/risk,risk=risk,minutes=end-stamp,price=price,anchor=anchor,
                dense_fraction=fraction)
            for label,sign in (("back",side),("away",-side)):
                status,low,high,when=outcome(t,v,i,end,sign,price+sign*room,risk)
                row.update({label+"_status":status,label+"_low":low,label+"_high":high,label+"_end":when})
            yield row,make_tokens(v,i,anchor,side,risk,width)


def run():
    DEST.mkdir(exist_ok=True)
    t,v=load_minutes()
    rows=[];seq=[];calendar=[]
    for date in pd.bdate_range("2013-01-01","2025-09-30"):
        day=date.strftime("%Y-%m-%d")
        start=calclock(day,"08:00","Europe/London")
        end=calclock(day,"16:00","America/New_York")
        l,r=t.searchsorted([start,end])
        if r==l: continue
        calendar.append(dict(day=day,observed_mins=r-l,expected_mins=end-start))
        for record,block in day_rows(t,v,day):
            rows.append(record)
            seq.append(block)
        if date.month==1 and date.day<=3 and date.weekday()==0: print(day,len(rows),flush=True)
    f=pd.DataFrame(rows)
    assert not f.duplicated(["day","bank","minute"]).any()
    f.to_parquet(DEST/"profiles.parquet",index=False,compression="zstd")
    np.save(DEST/"sequence.npy",np.stack(seq))
    pd.DataFrame(calendar).to_csv(DEST/"calendar.csv",index=False)
    (DEST/"semantics.json").write_text(json.dumps(dict(tokens=TOKENS,rows=len(f),banks=BANKS,
        status={"0":"missing","1":"take","2":"stop","3":"clock","4":"intrabar ambiguous","5":"unentered at open"},
        clock="UTC integer minutes, signals use completed earlier minute closes",sides="unobserved",
        source=str(CSV)),indent=2))
    print("done",len(f),flush=True)


if __name__=="__main__":
    run()
