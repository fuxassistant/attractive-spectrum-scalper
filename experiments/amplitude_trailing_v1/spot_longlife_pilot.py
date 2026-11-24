"""One fixed two-hour corridor, an unchanged fade after the first or second roundtrip."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .build import sha256,write_json
from .spot_signal import align_bars,historical_years


SPEC=dict(scope='Development-only XAUUSD M1 2018-2022; single frozen geometry and two one-shot timing alternatives; no parameter search.',
    schedule='UTC weekdays 00:15,02:15,...,18:15. Nonoverlapping 120-minute episode paths. Fixed L/H=10/90% of preceding 48 complete closes. Require W>=0.20 and last closed mark inside [L,H]. No future-completeness admission filter. Prior ATR10 from true ranges.',
    trips='First observed armed band visit after birth sets permanently defended side. Own visit requires prior approach from 0.35W and close in [-.20,.18] W; opposite requires prior approach from .65W and close in [.82,1.20] W. Each own→opposite→own closes one roundtrip. A sensitivity counts literal wall marks in [-.2,0] and [1,1.2] W for the same defended side.',
    death='Stop at first missing required complete M1 bar, at 120 minutes, at two consecutive closes beyond the same wall by max(.20W,.50ATR,.15 USD/oz), or immediately on a close beyond max(.60W,1.50ATR,.50 USD/oz). No re-entry into a dead object.',
    order='At first or second completed trip, two independent counterfactual one-shot policies place a market order at the next open, if enough clock time remains for 9 minutes. No overlapping episodes or simultaneous live alternatives in one account. Close-trigger stop .10W outside defended wall, target .50W inward, force close at next open after confirmed zone death, or after 9min. Fixed cost .50 USD/oz; missing open/close before exit UNKNOWN. No unobserved cash filled with zero. WAIT when no trigger. R=max(.20,.25W).',
    reporting='All scheduled origins, eligible and first-touch/measured 1/2+ episodes, unique UTC dates/weeks, cash per scheduled episode with explicit price/maturity censoring, cash and path quality after each trigger. Case chart first fully observed >=2 by time, independent of cash. Secondary price bound sensitivity cannot affect the chosen trade.')


@njit(cache=True)
def step_visit(u,a,b,literal=False):
    a|=u>=.35;b|=u<=.65;wall=0
    if a and -.20<=u<=(1e-8 if literal else .18):wall=1;a=False
    elif b and (1.-1e-8 if literal else .82)<=u<=1.20:wall=-1;b=False
    return wall,a,b


@njit(cache=True)
def advance(side,visit,state,count):
    if visit==side:
        if state==2:count+=1
        state=1
    elif visit==-side and state==1:state=2
    return state,count


@njit(cache=True)
def one_path(future,previous,lo,hi,atr):
    W=hi-lo;u=(previous-lo)/W;low_arm=(u>=.35);hi_arm=(u<=.65);lc=low_arm;hc=hi_arm
    side=state=count=literal_state=literal_count=lastoutside=0
    first_visit=first_other=t1=t2=second_other=-1;end=120;reason=0;visits=0
    close_limit=max(.20*W,.5*atr,.15);shock=max(.60*W,1.5*atr,.50)
    for j in range(120):
        if not np.isfinite(future[j,:4]).all():end=j;reason=3;break
        close=future[j,3];below=lo-close;above=close-hi;outside=1 if below>=close_limit else -1 if above>=close_limit else 0
        if max(below,above)>=shock or (outside!=0 and lastoutside==outside):
            end=j+1;reason=1 if below>above else 2;break
        lastoutside=outside;u=(close-lo)/W
        hit,low_arm,hi_arm=step_visit(u,low_arm,hi_arm);lit,lc,hc=step_visit(u,lc,hc,True)
        if hit:visits+=1
        if side==0 and hit:side=hit;first_visit=j
        if not side:continue
        old=count;prior=state;state,count=advance(side,hit,state,count) if hit else (state,count)
        if prior==1 and state==2:
            if count==0 and first_other<0:first_other=j
            if count==1 and second_other<0:second_other=j
        if count>old:
            if count==1:t1=j
            if count==2:t2=j
        if lit:literal_state,literal_count=advance(side,lit,literal_state,literal_count)
    return side,first_visit,first_other,t1,second_other,t2,count,literal_count,end,reason,visits


@njit(cache=True)
def order(fut,side,signal,lo,hi,end,death):
    # status 0 observed abstention, 1 closed, 2 unknown path, 3 late for full nine-minute risk budget.
    # A future gap cannot turn an already closed order into an unknown trade.
    if signal<0:return (2 if death==3 and end<=110 else 0),np.nan,np.nan,np.nan,-1,-1,-1
    if signal>110:return 3,np.nan,np.nan,np.nan,-1,-1,-1
    fill=signal+1;paid=fut[fill,0]
    if not np.isfinite(paid):return 2,np.nan,np.nan,np.nan,fill,-1,-1
    W=hi-lo;edge=lo if side==1 else hi;stop=edge-side*.10*W;target=edge+side*.50*W
    pending=0;adverse=peak=give=0.
    for t in range(fill,fill+10):
        opening=fut[t,0]
        if not np.isfinite(opening):return 2,np.nan,np.nan,np.nan,fill,-1,-1
        z=side*(opening-paid);adverse=max(adverse,-z);peak=max(peak,z);give=max(give,peak-z)
        if pending or t==fill+9:return 1,z-.50,adverse,give,fill,t,pending if pending else 4
        if not np.isfinite(fut[t,:4]).all():return 2,np.nan,np.nan,np.nan,fill,-1,-1
        close=fut[t,3];z=side*(close-paid);adverse=max(adverse,-z);peak=max(peak,z);give=max(give,peak-z)
        if death in (1,2) and t+1==end:pending=3
        elif side*(close-stop)<=0:pending=1
        elif side*(close-target)>=0:pending=2
    return 2,np.nan,np.nan,np.nan,fill,-1,-1


@njit(cache=True)
def process(bars,times):
    n=len(times);out=np.full((n,30),np.nan)
    for i,t in enumerate(times):
        hist=bars[t-48:t];out[i,0]=1 # no history
        if len(hist)<48 or not np.isfinite(hist[:,:4]).all():continue
        low,high=np.quantile(hist[:,3],.1),np.quantile(hist[:,3],.9);out[i,1]=low;out[i,2]=high
        if high-low<.20:out[i,0]=2;continue
        last=hist[-1,3]
        if last<low or last>high:out[i,0]=3;continue
        atr=0.
        for j in range(38,48):
            h,l,p=hist[j,1],hist[j,2],hist[j-1,3];atr+=.1*max(h-l,abs(h-p),abs(l-p))
        out[i,0]=0;out[i,3]=atr;fut=bars[t:t+121]
        side,first,other,t1,other2,t2,trips,literal,end,reason,visits=one_path(fut,last,low,high,atr)
        out[i,4:15]=np.array([side,first,other,t1,other2,t2,trips,literal,end,reason,visits])
        for k,sig in enumerate((t1,t2)):
            st,cash,mae,give,fi,ex,how=order(fut,side,sig,low,high,end,reason)
            out[i,15+7*k:22+7*k]=np.array([st,cash,mae,give,fi,ex,how])
    return out[:,:29]


COLS=['birth_status','lower','upper','atr','side','first_visit','opposite1','return1','opposite2','return2','trips','literal','end_minute','end_reason','visits']
COLS += [a+'_'+str(k) for k in (1,2) for a in ['status','net','mae','give','fill','exit','exit_reason']]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--rebuild',action='store_true');a=ap.parse_args();out=a.out
    if out.exists():
        import json
        if not a.rebuild or json.loads((out/'protocol.json').read_text(encoding='utf8'))['spec']!=SPEC:raise ValueError('Refusing to overwrite another pilot or protocol')
    else:out.mkdir(parents=True)
    write_json(out/'protocol.json',dict(spec=SPEC,code=sha256(Path(__file__))));years=[];chosen=False
    for yr,raw in historical_years():
        if yr<2018:continue
        mins=raw.timestamp_ms.to_numpy()//60000;days=np.arange(mins.min()//1440,mins.max()//1440+1)
        days=days[pd.to_datetime(days,unit='D',utc=True).weekday<5];grid=(days[:,None]*1440+np.arange(15,1096,120)).ravel()
        bars,t=align_bars(raw,grid);bars=np.vstack([bars,np.full((130,5),np.nan)])
        frame=pd.DataFrame(process(bars,t),columns=COLS);frame.insert(0,'minute',grid);frame['day']=grid//1440;frame['year']=yr;frame['week']=(frame.day+3)//7
        if not chosen:
            # Fully observed until economic closure/episode end. This rule never reads the sign or amount of either return.
            ex=np.flatnonzero(frame.trips.ge(2)&frame.end_reason.ne(3)&frame.status_1.eq(1)&frame.status_2.eq(1))
            if len(ex):
                idx=int(ex[0]);rr=frame.iloc[idx];end=int(rr.end_minute);b=t[idx];j=max(end,int(rr.exit_1),int(rr.exit_2));df=pd.DataFrame(bars[b-48:b+j+1,:4],columns=['open','high','low','close']);df['relative_minute']=np.arange(-48,j+1);df.to_csv(out/'example_raw.csv',index=False)
                write_json(out/'example.json',dict(selection='First by chronological birth with 2 observed returns both scored and no unresolved episode gap; no selection by PnL.',record=rr.to_dict()));chosen=True
        years.append(frame);print(yr,len(frame),int(frame.birth_status.eq(0).sum()),flush=True)
    f=pd.concat(years,ignore_index=True);f.to_parquet(out/'episodes.parquet',index=False,compression='zstd')
    write_json(out/'complete.json',dict(status='PRE2023_LONG_LIFE_SINGLE_PROTOCOL',origin_count=len(f),episodes_sha=sha256(out/'episodes.parquet'),protocol_sha=sha256(out/'protocol.json')))


if __name__=='__main__':main()
