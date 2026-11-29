"""Causal closed-M1 spot-gold benchmark with explicit ambiguous standing-barrier bounds."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from numba import njit
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

HERE=Path(__file__).parent
SOURCE=Path("D:/Depth/m5/data/ctrader_xauusd_m1.zip")
META=SOURCE.with_name("xauusd_m1_full.csv.metadata.json")
SCALES=[12,24,48]
FEATURES=["width","drift_half_w","position","low_visits","high_visits","cycles","center_crossings",
          "outside","dwell_low","dwell_high","compression","asymmetry","atr_ratio","travel_eff","tick_activity_ratio","last_range_r"]
# Width units: inset, close confirmation, target, exterior stop. Then max minutes, peak activation R, distance R.
MENU=np.array([[.12,.0,.50,.10,3,-1,0],[.12,.12,.50,.10,9,-1,0],
               [.22,.12,.85,.20,6,-1,0],[.12,.12,.85,.10,9,.5,.5],
               [.12,.0,1.25,.20,9,.75,1.],[.22,.0,.50,.10,6,.5,.35]],dtype=np.float64)
RESULT=["status","gross","mae_close","giveback_close","fill_bar","hold_min","side","amended",
        "standing_gross_lo","standing_gross_hi","standing_mae_lo","standing_mae_hi"]
DAY=1440


@njit(cache=True)
def zone(hist,tilted):
    # Each element is one already closed quote bar, in ascending UTC.
    n=len(hist);h=n//2
    price=hist[:,3].copy()
    a=price[:h]
    m=h//2
    slope=(np.median(a[m:])-np.median(a[:m]))/(h*.5) if tilted else 0.
    clip=1.5*np.ptp(a)/h
    slope=max(-clip,min(clip,slope))
    resid=a-slope*np.arange(h)
    low=np.quantile(resid,.1);high=np.quantile(resid,.9);width=high-low
    features=np.full(16,np.nan)
    if width<.20:return low,high,features
    z=(price[h:]-low-slope*np.arange(h,n))/width
    lo_arm=hi_arm=False
    low_n=high_n=halves=crosses=last=mid_side=0
    for p in z:
        lo_arm|=p>=.35;hi_arm|=p<=.65
        wall=0
        if lo_arm and -.2<=p<=.18:low_n+=1;wall=-1;lo_arm=False
        elif hi_arm and .82<=p<=1.2:high_n+=1;wall=1;hi_arm=False
        if wall:
            if last and wall!=last:halves+=1
            last=wall
        middle=-1 if p<=.4 else 1 if p>=.6 else 0
        if middle:
            if mid_side and middle!=mid_side:crosses+=1
            mid_side=middle
    bot,top=np.quantile(z,.1),np.quantile(z,.9)-1
    bars=hist[:,1]-hist[:,2]
    values=(width,slope*h/width,z[-1],float(low_n),float(high_n),float(halves//2),float(crosses),
            np.mean((z<0)|(z>1)),np.mean((z>=-.2)&(z<=.18)),np.mean((z>=.82)&(z<=1.2)),
            bot-top,abs(bot+top),np.mean(bars[h:])/max(.01,np.mean(bars[:h])),
            abs(price[-1]-price[h])/max(.01,np.sum(np.abs(np.diff(price[h:])))),
            np.mean(hist[h:,4])/max(1.,np.mean(hist[:h,4])),bars[-1]/width)
    for j in range(16):features[j]=values[j]
    return low+slope*(n-1),high+slope*(n-1),features


@njit(cache=True)
def trail(mark,peak,stop,activation,width,risk,fee):
    if activation<0 or peak-fee<activation*risk:return stop
    candidate=peak-width*risk
    # Signal and amendment are known after this close. Reject if price is already through.
    if candidate<mark:return max(candidate,stop)
    return stop


@njit(cache=True)
def exits(future,fill,side,sl,tp,hold,activation,width,risk,fee):
    raw=np.full(12,np.nan)
    raw[0]=2;raw[4]=fill;raw[6]=side
    paid=future[fill,0]
    sl=(sl-paid)*side;tp=(tp-paid)*side
    close_stop=standing_stop=sl
    close_peak=0.;adverse=dd=0.;amended=0
    pending=False;close_done=False;standing=False
    stand_mae=0.
    for k in range(hold+1):
        bar=future[fill+k]
        if not np.isfinite(bar[0]):break
        op=(bar[0]-paid)*side
        if not close_done:
            close_peak=max(close_peak,op);adverse=max(adverse,-op);dd=max(dd,close_peak-op)
            if k==hold or pending:
                raw[0:4]=np.array([1.,op,adverse,dd]);raw[5]=k;raw[7]=amended;close_done=True
        if not standing:
            if k==hold or op<=standing_stop or op>=tp:
                raw[8]=raw[9]=op;raw[10]=raw[11]=max(stand_mae,-op);standing=True
        if close_done and standing:break
        if k==hold:break
        lo=min((bar[1]-paid)*side,(bar[2]-paid)*side)
        hi=max((bar[1]-paid)*side,(bar[2]-paid)*side)
        cl=(bar[3]-paid)*side
        if not standing:
            stop_hit=lo<=standing_stop
            target_hit=hi>=tp
            if stop_hit or target_hit:
                raw[8]=(standing_stop if stop_hit else tp)
                raw[9]=(tp if target_hit else standing_stop)
                # Order within an OHLC bar is unknown; bound adverse marks before fill.
                raw[10]=max(stand_mae,-op,-standing_stop if stop_hit and not target_hit else 0.)
                raw[11]=max(stand_mae,-op,-max(lo,standing_stop))
                standing=True
            else:stand_mae=max(stand_mae,-lo)
        if not close_done:
            close_peak=max(close_peak,cl);adverse=max(adverse,-cl);dd=max(dd,close_peak-cl)
            pending=cl<=close_stop or cl>=tp
            if not pending:
                nextstop=trail(cl,close_peak,close_stop,activation,width,risk,fee)
                amended+=int(nextstop>close_stop);close_stop=nextstop
        if not standing:
            # Max favorable eligible mark for this standing variant is computed from its own close/open history.
            # Both paths share pre-exit prices until one exits; after close-only exit, continue local tracking.
            pk=0.
            for j in range(k+1):
                pk=max(pk,(future[fill+j,3]-paid)*side,(future[fill+j,0]-paid)*side)
            standing_stop=trail(cl,pk,standing_stop,activation,width,risk,fee)
    return raw


@njit(cache=True)
def outcomes(future,previous,low,high,tactics,fee):
    output=np.full((len(tactics),3,12),np.nan)
    width=high-low;risk=max(.20,.25*width)
    near=0 if previous<=(low+high)*.5 else 1
    for k in range(len(tactics)):
        inset,confirmation,tp,sl,hold,activation,distance=tactics[k]
        temp=np.full((2,12),np.nan)
        signals=np.full(2,-1,np.int64)
        for j in range(2):
            side=1 if j==0 else -1;edge=low if side==1 else high
            trigger=edge+side*inset*width
            status=0;old=previous
            for i in range(2):
                bar=future[i]
                if not np.isfinite(bar[0]):status=2;break
                extreme=bar[2] if side==1 else bar[1]
                if side*(old-trigger)>0 and side*(extreme-trigger)<=0 and (
                        confirmation==0 or side*(bar[3]-trigger)>=confirmation*width):
                    signals[j]=i
                    if not np.isfinite(future[i+1,0]):
                        status=2
                    else:
                        temp[j]=exits(future,i+1,side,edge-side*sl*width,edge+side*tp*width,
                                      int(hold),activation,distance,risk,fee)
                        status=-1
                    break
                old=bar[3]
            if status>=0:
                temp[j,0]=status;temp[j,6]=side
                if status==0:temp[j,1]=0.;temp[j,8:10]=0.
        output[k,0]=temp[near];output[k,1]=temp[1-near]
        ta,tb=temp[0,4],temp[1,4]
        if np.isfinite(ta) and (not np.isfinite(tb) or ta<tb):output[k,2]=temp[0]
        elif np.isfinite(tb) and (not np.isfinite(ta) or tb<ta):output[k,2]=temp[1]
        elif (signals[0]>=0 and signals[0]==signals[1]) or (temp[0,0]!=2 and temp[1,0]!=2):
            output[k,2,0:2]=0.;output[k,2,8:10]=0.
        else:output[k,2,0]=2.
    return output


@njit(cache=True)
def scan(bars,anchors,fee):
    scales=(12,24,48)
    x=np.full((len(anchors),3,2,16),np.nan,dtype=np.float32)
    y=np.full((len(anchors),3,2,len(MENU),3,12),np.nan,dtype=np.float32)
    y[...,0]=4;y[...,1]=0.;y[...,8]=0.;y[...,9]=0.
    for i,t in enumerate(anchors):
        for s,lb in enumerate(scales):
            look=bars[t-lb:t]
            if not np.isfinite(look[:,0]).all():continue
            for k in range(2):
                lower,upper,z=zone(look,k==1)
                if not np.isfinite(z[0]):continue
                x[i,s,k]=z
                y[i,s,k]=outcomes(bars[t:t+12],look[-1,3],lower,upper,MENU,fee)
    return x,y


def years(source,start,end):
    with ZipFile(source) as z,z.open("xauusd_m1_full.csv") as stream:
        pending={}
        previous=-1
        for chunk in pd.read_csv(stream,usecols=["timestamp_ms","open","high","low","close","tick_volume"],chunksize=100000):
            t=chunk.timestamp_ms.to_numpy()
            if t[0]<=previous or np.any(np.diff(t)<=0) or (t%60000).any():raise ValueError("Nonmonotone or off-minute input bars")
            previous=t[-1]
            yr=pd.to_datetime(t,unit="ms",utc=True).year.to_numpy()
            for yy in np.unique(yr):
                if start<=yy<end:pending.setdefault(yy,[]).append(chunk[yr==yy])
            for yy in sorted(list(pending)):
                if yy<yr[-1]:yield yy,pd.concat(pending.pop(yy),ignore_index=True)
            if yr[-1]>=end:break
        for yy in sorted(pending):yield yy,pd.concat(pending[yy],ignore_index=True)


def build(out,start,end,fee):
    if end>2026:raise ValueError("2026 data reserved")
    out.mkdir(parents=True,exist_ok=True);meta=json.loads(META.read_text())
    zipped=sha256(SOURCE)
    if zipped!=meta["zip_sha256"]:raise ValueError("Archive fingerprint differs")
    cfg=dict(source=sha256(Path(__file__)),protocol=sha256(HERE/"spot_protocol.json"),storage=zipped,years=[start,end],
             fee=fee,features=FEATURES,metrics=RESULT,actions=MENU.tolist(),scales=SCALES,
             price_contract=meta["contract"],source_description=meta["source"])
    pp=out/"protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=cfg and any(out.glob("*.npz")):
        raise ValueError("Changed spot settings after completed partitions")
    write_json(pp,cfg)
    notes=[]
    for yr,df in years(SOURCE,start,end):
        target=out/(str(yr)+".npz")
        if target.exists():continue
        mins=df.timestamp_ms.to_numpy()//60000;source=df[["open","high","low","close","tick_volume"]].to_numpy()
        if not np.isfinite(source).all() or (source[:,:4]<=0).any() or (source[:,1]<source[:,:4].max(1)).any() or (source[:,2]>source[:,:4].min(1)).any():
            raise ValueError("Malformed OHLC")
        # Year edges have explicit missing history, and all Saturday/Sunday game clocks are excluded.
        first=mins[0]//DAY*DAY
        last=mins[-1]//DAY*DAY
        bars=np.full((last-first+DAY+96,5),np.nan)
        bars[mins-first+48]=source
        days=np.arange(first,last+1,DAY,dtype=np.int64)
        wd=pd.to_datetime(days,unit="m",utc=True).weekday
        days=days[wd<5]
        anchors=(days[:,None]+np.arange(15,20*60+16,6)).ravel()
        x,y=scan(bars,anchors-first+48,fee)
        with target.with_suffix(".partial").open("wb") as fh:
            np.savez_compressed(fh,minute=anchors,x=x,y=y)
        target.with_suffix(".partial").replace(target)
        notes.append((yr,len(df),len(anchors)))
        print(yr,len(df),len(anchors),flush=True)
    manifest={str(y):sha256(out/(str(y)+".npz")) for y in range(start,end)}
    write_json(out/"complete.json",manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    p.add_argument("--start",type=int,default=2012);p.add_argument("--end",type=int,default=2023)
    p.add_argument("--fee",type=float,default=.50);a=p.parse_args();build(a.out,a.start,a.end,a.fee)
