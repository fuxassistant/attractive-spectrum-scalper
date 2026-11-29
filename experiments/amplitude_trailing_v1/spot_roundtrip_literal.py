"""Sensitivity to requiring a full paid price-width between opposite observed closes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .build import sha256,write_json
from .spot_signal import historical_years,align_bars


@njit(cache=True)
def literal(u,reset):
    # A close in the exterior 20% tolerance must actually reach the standing wall, rather than its inner band.
    eps=1.e-8;lo=hi=False;state=count=0
    for v in u:
        if reset and (v<-.2-eps or v>1.2+eps):
            lo=hi=False;state=count=0;continue
        lo|=v>=.35;hi|=v<=.65
        if lo and -.2-eps<=v<=eps:
            if state==2:count+=1
            state=1;lo=False
        elif hi and 1.-eps<=v<=1.2+eps:
            if state==1:state=2
            hi=False
    return count


@njit(cache=True)
def measure(bars,points,steps,look,tilt,edge,width,side):
    result=np.zeros((len(look),2),np.int16)
    for i,t in enumerate(points):
        n=look[i];h=n//2;first=bars[t-n:t-h,3]
        s=(np.median(first[h//2:])-np.median(first[:h//2]))/(.5*h) if tilt[i] else 0.
        span=1.5*np.ptp(first)/h;s=max(-span,min(span,s));u=np.empty(h+steps[i]-1)
        for j in range(len(u)):
            k=t-h+j;past_edge=edge[i]+s*min(0,k-t+1);u[j]=side[i]*(bars[k,3]-past_edge)/width[i]
        result[i,0]=literal(u,False);result[i,1]=literal(u,True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);a=p.parse_args();records=[]
    for yr,raw in historical_years():
        if yr<2018:continue
        f=a.source/str(yr);x=pd.read_parquet(f/'states.parquet');y=pd.read_parquet(f/'outcomes.parquet',columns=['minute','action','net','strong_class'])
        d=x[x.benchmark&x.near.eq(1)].merge(y,on=['minute','action'],validate='1:1').reset_index(drop=True)
        bars,pts=align_bars(raw,d.minute.to_numpy());sg=d.side.to_numpy(int);e=np.where(sg==1,d.lower,d.upper)
        val=measure(bars,pts,d.signal_step.to_numpy('i8'),d.lookback.to_numpy('i8'),d.tilted.to_numpy(bool),e,d.W.to_numpy(),sg)
        d['literal_any']=val[:,0];d['literal_alive']=val[:,1];records.append(d)
    q=pd.concat(records);q[['minute','action','event_minute','literal_any','literal_alive']].to_parquet(a.source/'literal_counts.parquet',index=False,compression='zstd')
    rows=[]
    for name in ('literal_any','literal_alive'):
        for count in (0,1,2):
            g=q[np.minimum(q[name],2)==count];k=g[g.strong_class<3]
            rows.append(dict(definition=name,bucket=count,rows=len(g),days=g.day.nunique(),weeks=g.week.nunique(),years=g.year.nunique(),
              known_trade=int(g.net.notna().sum()),net=g.net.mean(),known_paths=len(k),strong_escape=int((k.strong_class==1).sum()),center=int((k.strong_class==0).sum())))
    pd.DataFrame(rows).to_csv(a.source/'literal_support.csv',index=False)
    write_json(a.source/'literal_receipt.json',dict(status='PRE2023_LITERAL_EDGE_SENSITIVITY',original_gates=len(q),
             rule='Own closed mark in [-.20,0] W, opposite [1,1.20] W, numerical tolerance 1e-8 W; same hysteresis, history ends before current trigger.',
             original=sha256(a.source/'complete.json'),code=sha256(Path(__file__))))


if __name__=='__main__':main()
