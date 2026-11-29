"""Count complete directional corridor circuits before each historical spot-gold signal."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .build import sha256,write_json
from .spot_bars import zone
from .spot_signal import align_bars,historical_years
from .spot_trend_risk import INELIGIBLE,path


@njit(cache=True)
def rotations(u,reset=False,require_middle=False):
    """Distinct armed edge visits; only defended→opposite→defended earns a circuit."""
    near_arm=far_arm=False;sequence=0;trips=0;touch=0;far=0;middle=False;last=-1;ended=-1
    for i in range(len(u)):
        p=u[i]
        if reset and (p<-.20 or p>1.20):
            near_arm=far_arm=middle=False;sequence=trips=touch=far=0;last=ended=-1;continue
        near_arm|=p>=.35;far_arm|=p<=.65
        middle|=.35<=p<=.65
        if near_arm and -.2<=p<=.18:
            touch+=1;near_arm=False
            if sequence==2 and (middle or not require_middle):
                trips+=1;ended=i
            sequence=1;last=i;middle=False
        elif far_arm and .82<=p<=1.20:
            far+=1;far_arm=False
            if sequence==1 and (middle or not require_middle):sequence=2
            elif sequence!=2:sequence=0
            middle=False
    return trips,touch,far,last,ended


@njit(cache=True)
def prefixes(bars,anchors,step,look,tilt,side):
    out=np.full((len(anchors),19),np.nan)
    for i in range(len(anchors)):
        t=anchors[i];n=look[i];h=n//2;sg=side[i];m=t+step[i];hist=bars[t-n:t]
        lo,hi,z=zone(hist,tilt[i]);W=hi-lo;edge=lo if sg==1 else hi
        a=hist[:h,3];s=(np.median(a[h//2:])-np.median(a[:h//2]))/(.5*h) if tilt[i] else 0.
        s=max(-1.5*np.ptp(a)/h,min(1.5*np.ptp(a)/h,s))
        # The trading signal's own candle is always withheld, including on the second observation minute.
        u=np.empty(h+step[i]-1)
        for k in range(len(u)):
            j=t-h+k;wall=edge+s*min(0,j-(t-1));u[k]=sg*(bars[j,3]-wall)/W
        anchor_trips=rotations(u[:h]);permissive=rotations(u)
        alive=rotations(u,True);middle=rotations(u,True,True)
        atr=0.
        for j in range(t-10,t):
            H,L,P=bars[j,1],bars[j,2],bars[j-1,3];atr+=.1*max(H-L,abs(H-P),abs(L-P))
        cur=sg*(bars[m-1,3]-edge);a0=max(.25*W,.5*atr,.15);med=max(.5*W,atr,.35);outer=max(W,2*atr,.80)
        near=-a0<cur<=.35*W
        out[i]=np.array([lo,hi,atr,cur/W,1. if near else 0.,z[5],anchor_trips[0],permissive[0],alive[0],middle[0],
            permissive[1],permissive[2],alive[1],alive[2],alive[4],a0,med,outer,W])
    return out


@njit(cache=True)
def outcomes(bars,loc,features,side):
    provided=np.full((len(loc),2),INELIGIBLE,np.int16)
    for i in range(len(loc)):
        if features[i,4]!=1:continue
        sg=side[i];wall=features[i,0] if sg==1 else features[i,1];center=.5*features[i,18]
        for sev in range(2):
            a=features[i,15+sev];b=features[i,16+sev]
            provided[i,sev]=path(bars,loc[i],sg,wall,center,a,b)[0]
    return provided


NAMES=["lower","upper","atr10","position_w","near","old_cycles","preanchor_roundtrips","direct_roundtrips","alive_roundtrips",
    "middle_roundtrips","near_visits","far_visits","alive_near_visits","alive_far_visits","last_complete_offset","a_soft","b_soft","b_strong","W"]


def year_data(raw,year,post,base,out):
    s=post/str(year);b=base/str(year);folder=out/str(year);folder.mkdir(exist_ok=True)
    x=pd.read_parquet(s/'states.parquet',columns=['minute','event_minute','action','signal_step','lookback','tilted','side','cycles','width'])
    benchmark=pd.read_parquet(b/'states.parquet',columns=['minute','action','near_wall']).rename(columns={'near_wall':'original_near'})
    x=x.merge(benchmark,on=['minute','action'],how='left',validate='1:1');x['benchmark']=x.original_near.notna()
    x['tactic']=x.action%18//3;x=x[x.benchmark|(x.tactic==1)].copy().reset_index(drop=True)
    x['fixed']=x.tactic.eq(1);x['phase']=((x.minute%1440-15)//6)%2;x['year']=year;x['day']=x.minute//1440;x['week']=(x.day+3)//7
    bars,t=align_bars(raw,x.minute.to_numpy());step=x.signal_step.to_numpy('i8');side=x.side.to_numpy('i8')
    vals=prefixes(bars,t,step,x.lookback.to_numpy('i8'),x.tilted.to_numpy(bool),side)
    z=pd.DataFrame(vals,columns=NAMES);x=pd.concat([x,z],axis=1)
    if not np.array_equal(x.cycles,x.old_cycles) or not np.array_equal(x.loc[x.benchmark,'original_near'].astype(bool),x.loc[x.benchmark,'near'].astype(bool)):raise ValueError('Geometry, timing, or primary sampling mismatch')
    if (x.middle_roundtrips>x.alive_roundtrips).any() or (x.alive_roundtrips>x.direct_roundtrips).any():raise ValueError('Invalid nested circuit counts')
    x.to_parquet(folder/'states.parquet',index=False,compression='zstd')
    target=outcomes(bars,t+step,vals,side)
    y=pd.read_parquet(s/'outcomes.parquet',columns=['minute','action','status','gross','mae_close','giveback_close'])
    y=x[['minute','action','W']].merge(y,on=['minute','action'],validate='1:1');y['net']=np.where(y.status==1,y.gross-.50,np.nan)
    y['risk']=np.maximum(.20,.25*x.width);y['tail']=y.net<=-np.maximum(1.,1.5*y.risk)
    y['soft_class']=target[:,0];y['strong_class']=target[:,1]
    pred=pd.read_parquet(b/'outcomes.parquet',columns=['minute','action','strong_class','soft_class']);check=x.loc[x.benchmark,['minute','action']].merge(y,on=['minute','action']).merge(pred,on=['minute','action'],suffixes=('','_source'))
    if not np.array_equal(check.strong_class,check.strong_class_source) or not np.array_equal(check.soft_class,check.soft_class_source):raise ValueError('Fixed benchmark outcomes changed')
    y.to_parquet(folder/'outcomes.parquet',index=False,compression='zstd')
    write_json(folder/'complete.json',dict(year=year,n=len(x),original=int(x.benchmark.sum()),fixed=int(x.fixed.sum()),states=sha256(folder/'states.parquet'),outcomes=sha256(folder/'outcomes.parquet')))


def build(post,base,out):
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(years=list(range(2018,2023)),source=sha256(base/'complete.json'),source_signal=sha256(post/'complete.json'),code=sha256(Path(__file__)),
      historical_clock='Frozen first half 12/24/48 min. Observe second half, plus first waiting candle only when signal closed on second candle. Never include the signal candle itself. Edges projected historically only after their formation, then fixed from original anchor.',
      measures='Original any-side legs//2, side-anchored unbroken or cumulative defended→opposite→defended. Armed visits require prior close >=0.35W inward or <=0.65W on opposite edge, then a close in [-.20,.18] or [.82,1.20] W. Unbroken resets on closes outside [-.20,1.20]. Secondary requires observed [.35,.65] mid close on each leg.',
      constant_plan='Tactic index 1, inset .12W, close-confirm .12W, target .50W, stop .10W, hold<=9m, hard close, fixed fee .50 USD/oz. Only already observed signals, retain unique slot/scale/tilt/side. Same source price game and warmup.',
      scope='Development only, historical states and actual original order outcomes from 2018 through 2022. No 2023 or later. Separate files, previous artifacts unchanged.')
    write_json(out/'protocol.json',spec)
    for yr,raw in historical_years():
        if yr<2018:continue
        if yr>2022:raise ValueError('Disallowed date')
        if not (out/str(yr)/'complete.json').exists():year_data(raw,yr,post,base,out)
        print(yr,flush=True)
    write_json(out/'complete.json',dict(years={y:sha256(out/str(y)/'complete.json') for y in range(2018,2023)},protocol=sha256(out/'protocol.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('post','baseline','out'):p.add_argument(arg,type=Path)
    v=p.parse_args();build(v.post,v.baseline,v.out)
