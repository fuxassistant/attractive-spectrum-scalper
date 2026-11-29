"""Native M1 competing paths from an already observed corridor wall signal."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .build import HERE,sha256,write_json
from .spot_bars import zone
from .spot_signal import align_bars,historical_years

CENTER,ESCAPE,NEITHER,AMBIGUOUS,GAP,INELIGIBLE=range(6)
BASE=["width","atr10","width_atr","u0_w","drift_half_w","side","lookback","tilted","target_w","stop_w",
      "max_hold","confirmation","soft_arm_w","soft_break_w","strong_arm_w","strong_break_w"]
LIFE=["near_inward_shift","far_inward_shift","one_side_squeeze","compress_sum","near_arrivals","resolved_return",
      "resolved_failure","wall_jump_without_visit","last_touch_age","prior_near_dwell","prior_outside",
      "cycles","center_crossings","atr_ratio","travel_eff","low_visits","high_visits"]
CANDLE=["penetration","close_from_trigger","signed_body","signed_ext_up","signed_ext_down","bar_range_w","tick_activity_5"]
EXTRA=["lower","upper","atr10","u0_w","soft_arm_w","soft_break_w","strong_arm_w","strong_break_w",
       *LIFE[:11],"width_atr"]


@njit(cache=True)
def path(bar,offset,side,edge,centre,arm,outer,horizon=9):
    """Class, persistence resolution lower/upper minutes, an earlier unconfirmed outer wick."""
    armed=False;shock=0
    for j in range(horizon):
        i=offset+j
        if i>=len(bar) or not np.isfinite(bar[i,:4]).all():return GAP,j,j,shock
        o=(bar[i,0]-edge)*side;v1=(bar[i,1]-edge)*side;v2=(bar[i,2]-edge)*side
        low=min(v1,v2);high=max(v1,v2);cl=(bar[i,3]-edge)*side
        if o>=centre:return CENTER,j,j,shock
        if armed and o<=-outer:return ESCAPE,j,j,shock
        hit_center=high>=centre;hit_escape=armed and low<=-outer
        if hit_center and hit_escape:return AMBIGUOUS,j,j+1,shock
        if hit_center:return CENTER,j,j+1,shock
        if hit_escape:return ESCAPE,j,j+1,shock
        if not armed and low<=-outer:shock=1
        armed=cl<=-arm
    return NEITHER,horizon,horizon,shock


@njit(cache=True)
def prior(look,tilt,side,lo,hi):
    n=len(look);h=n//2;middle=h//2;w=hi-lo
    first=look[:h,3]
    slope=(np.median(first[middle:])-np.median(first[:middle]))/(h*.5) if tilt else 0.
    slope=max(-1.5*np.ptp(first)/h,min(1.5*np.ptp(first)/h,slope))
    edge=lo if side==1 else hi
    v=np.empty(n-h)
    for k in range(h,n):
        previous_edge=edge-slope*(n-1-k)
        v[k-h]=side*(look[k,3]-previous_edge)/w
    half=len(v)//2
    near_shift=np.quantile(v[half:],.1)-np.quantile(v[:half],.1)
    far_shift=np.quantile(v[:half],.9)-np.quantile(v[half:],.9)
    permitted=False;live=False;arr=ret=fail=jump=0;last=-1
    for k in range(len(v)):
        u=v[k]
        if live:
            if u>=.35:ret+=1;live=False
            elif u<-.20:fail+=1;live=False
        if permitted and not live:
            if -.20<=u<=.18:arr+=1;last=k;live=True;permitted=False
            elif u<-.2:jump+=1;permitted=False
        if u>=.35:permitted=True
    return np.array([near_shift,far_shift,far_shift-near_shift,near_shift+far_shift,float(arr),float(ret),float(fail),float(jump),
            float(len(v)-1-last) if last>=0 else np.nan,np.mean((v>=-.2)&(v<=.18)),np.mean(v<0)])


@njit(cache=True)
def extract(bars,anchors,steps,lookbacks,tilts,sides):
    n=len(anchors);features=np.full((n,20),np.nan);labels=np.full((n,2,4),-1,np.int16)
    active=np.zeros(n,np.bool_)
    for i in range(n):
        t=anchors[i];m=t+steps[i];lb=lookbacks[i];side=sides[i]
        hist=bars[t-lb:t];lo,hi,unused=zone(hist,tilts[i])
        w=hi-lo
        if not np.isfinite(unused[0]) or w<=0:raise ValueError("Unusable original mechanical geometry")
        if not np.isfinite(bars[t-11:t,:4]).all():continue
        atr=0.
        for j in range(t-10,t):
            high,low=bars[j,1],bars[j,2];prev=bars[j-1,3]
            atr+=max(high-low,abs(high-prev),abs(low-prev))*.10
        edge=lo if side==1 else hi
        u=side*(bars[m-1,3]-edge)
        a0=max(.25*w,.5*atr,.15);b0=max(.50*w,atr,.35)
        a1=b0;b1=max(w,2*atr,.80)
        features[i,:8]=np.array([lo,hi,atr,u/w,a0/w,b0/w,a1/w,b1/w])
        v=prior(hist,tilts[i],side,lo,hi)
        for k in range(11):features[i,8+k]=v[k]
        features[i,19]=w/max(.01,atr)
        active[i]=-a0<u<=.35*w
        if not active[i]:
            labels[i,0,0]=INELIGIBLE;labels[i,1,0]=INELIGIBLE;continue
        for sev in range(2):
            a=a0 if sev==0 else a1;b=b0 if sev==0 else b1
            cls,l,r,q=path(bars,m,side,edge,.5*w,a,b)
            labels[i,sev]=np.array([cls,l,r,q])
    return features,labels,active


def build_year(src,bench,raw,yr,out):
    selected=pd.read_parquet(bench/f"benchmark_{yr}.parquet")
    eligible=selected[selected.gate>0]
    events=pd.read_parquet(src/str(yr)/"states.parquet").merge(eligible[["minute","action","phase","event","mature","ok","gross","net","risk","favorable","strict"]],
                          on=["minute","action"],validate="1:1")
    # Take only the prespecified selected arm. A slot that produced no original signal has no wall choice.
    if len(events)!=len(eligible) or not np.array_equal(events.event_minute,events.event):raise ValueError("Gate clock changed")
    y=pd.read_parquet(src/str(yr)/"outcomes.parquet",columns=["minute","action","mae_close","hold_min","fill_bar"])
    y=events[["minute","action"]].merge(y,on=["minute","action"],validate="1:1")
    bars,t=align_bars(raw,events.minute.to_numpy());steps=(events.event-events.minute).to_numpy(np.int64)
    f,l,live=extract(bars,t,steps,events.lookback.to_numpy(np.int64),events.tilted.to_numpy(bool),events.side.to_numpy(np.int64))
    x=pd.DataFrame(f,columns=EXTRA);x=x.join(events[[k for k in BASE+LIFE+CANDLE if k not in x]],how="left")
    if not np.allclose(x.upper-x.lower,x.width,rtol=1e-5,atol=1e-5,equal_nan=False):raise ValueError("Bound audit failed")
    x.insert(0,"action",events.action);x.insert(0,"phase",events.phase);x.insert(0,"event",events.event)
    x.insert(0,"minute",events.minute);x["near_wall"]=live;x["year"]=yr
    z=events[["minute","action","event","ok","net","gross","risk","strict","favorable"]].copy()
    z["mae"]=y.mae_close;z["hold_min"]=y.hold_min
    for sv,name in enumerate(["soft","strong"]):
        for j,field in enumerate(["class","lower_min","upper_min","unconfirmed_wick"]):z[name+"_"+field]=l[:,sv,j]
    # Missing ATR support explicitly withholds primary admission; original geometry mask is verified above.
    if (live&(z.strong_class==ESCAPE)&~z.soft_class.isin([ESCAPE,AMBIGUOUS])).any():raise ValueError("Nonmonotone risk classes")
    folder=out/str(yr);folder.mkdir(exist_ok=True)
    x.to_parquet(folder/"states.parquet",index=False,compression="zstd");z.to_parquet(folder/"outcomes.parquet",index=False,compression="zstd")
    note=dict(year=yr,all_slots=len(selected),original_signals=len(events),near_wall=int(live.sum()),
        source_sha256=sha256(src/str(yr)/"complete.json"),benchmark_sha256=sha256(bench/f"benchmark_{yr}.parquet"),
        features_sha256=sha256(folder/"states.parquet"),outcomes_sha256=sha256(folder/"outcomes.parquet"))
    write_json(folder/"complete.json",note);return note


def main():
    p=argparse.ArgumentParser()
    for k in ("source","benchmark","out"):p.add_argument(k,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((HERE/"spot_trend_risk_protocol.json").read_text())
    identity=dict(cfg=cfg,code=sha256(Path(__file__)),source=sha256(a.source/"complete.json"),benchmark=sha256(a.benchmark/"complete.json"))
    if (a.out/"protocol.json").exists() and json.loads((a.out/"protocol.json").read_text())!=identity:raise ValueError("Changed trend-risk experiment")
    write_json(a.out/"protocol.json",identity);notes=[]
    for yr,raw in historical_years():
        if yr<2013:continue
        if yr not in range(2013,2023):raise ValueError("Unapproved source year")
        dest=a.out/str(yr)/"complete.json"
        note=json.loads(dest.read_text()) if dest.exists() else build_year(a.source,a.benchmark,raw,yr,a.out)
        notes.append(note);print(yr,note["near_wall"],flush=True)
    write_json(a.out/"complete.json",dict(status="PRE_2023_WALL_RISK_READY",years=notes,protocol_sha256=sha256(a.out/"protocol.json")))


if __name__=="__main__":main()
