"""Independent barrier timestamps, alternating edge labels and raw cash audit."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256,write_json
from .spot_signal import historical_years


def visits(u,previous,inner):
    n=len(u);seq=np.arange(n);out=np.zeros(n,int)
    for sign in (1,-1):
        from_wall=u if sign==1 else 1.-u;prev=previous if sign==1 else 1.-previous
        at=(from_wall>=-.2-(0 if inner else 1.e-8))&(from_wall<=(.18 if inner else 1.e-8));away=from_wall>=.35
        seen_departure=np.maximum.accumulate(np.r_[-1 if prev>=.35 else -2,np.where(away,seq,-2)])[1:]
        seen_visit=np.maximum.accumulate(np.r_[-2,np.where(at,seq,-2)])[:-1]
        out[at&(seen_departure>seen_visit)]=sign
    return out


def raw_trade(fut,signal,direction,lo,hi,end,death):
    if signal<0:return (2 if death==3 and end<=110 else 0),np.nan
    if signal>110:return 3,np.nan
    fill=signal+1;v=fut[fill:fill+10];s=direction;edge=lo if s==1 else hi;w=hi-lo
    if not np.isfinite(v[0,0]):return 2,np.nan
    close=s*(v[:-1,3]-edge);bad=np.flatnonzero(~np.isfinite(v[:-1]).all(1));term=np.flatnonzero((close<=-.10*w)|(close>=.50*w))
    where=9 if not len(term) else int(term[0])+1
    if death in (1,2) and end>=fill:where=min(where,end-fill)
    if (len(bad) and bad[0]<where) or not np.isfinite(v[where,0]):return 2,np.nan
    return 1,s*(v[where,0]-v[0,0])-.50


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();root=a.run;f=pd.read_parquet(root/'episodes.parquet');rng=np.random.default_rng(22051);total=trades=twos=0;worst=0.
    for yr,raw in historical_years():
        if yr<2018:continue
        all_=f[(f.year==yr)&f.birth_status.eq(0)];selected=set(all_.index[all_.trips>=2]);twos+=len(selected)
        for _,g in all_.groupby(['end_reason','side']):selected.update(rng.choice(g.index,min(5,len(g)),replace=False).tolist())
        raw=raw.set_index(raw.timestamp_ms//60000)
        for row in f.loc[sorted(selected)].itertuples():
            t=row.minute;hist=raw.reindex(np.arange(t-48,t));lo,hi=np.quantile(hist.close,[.1,.9]);w=hi-lo;prev=hist.close.to_numpy();tr=np.maximum.reduce([(hist.high-hist.low).to_numpy()[1:],np.abs(hist.high.to_numpy()[1:]-prev[:-1]),np.abs(hist.low.to_numpy()[1:]-prev[:-1])]);atr=tr[-10:].mean()
            if not np.allclose([lo,hi,atr],[row.lower,row.upper,row.atr],rtol=0,atol=1.e-8):raise ValueError('Birth mismatch')
            v=raw.reindex(np.arange(t,t+121))[['open','high','low','close']].to_numpy();marks=v[:120,3];good=np.isfinite(v[:120]).all(1);out=np.maximum(lo-marks,marks-hi)
            limit=max(.20*w,.5*atr,.15);alert=max(.6*w,1.5*atr,.5);up=marks-hi>=limit;dn=lo-marks>=limit
            confirmed=(out>=alert)|np.r_[False,(up[1:]&up[:-1])|(dn[1:]&dn[:-1])];trigger=np.flatnonzero(~good|confirmed);end=120;reason=0
            if len(trigger):
                at=int(trigger[0]);end=at+int(good[at]);reason=(1 if marks[at]<lo else 2) if good[at] else 3
            if [end,reason]!=[row.end_minute,row.end_reason]:raise ValueError('End mismatch')
            observed=(marks[:end-(reason in (1,2))]-lo)/w;previous=(prev[-1]-lo)/w
            hits=visits(observed,previous,True);touched=np.flatnonzero(hits);compressed=touched[np.r_[True,np.diff(hits[touched])!=0]] if len(touched) else np.array([],int)
            side=hits[compressed[0]] if len(compressed) else 0;count=max(0,(len(compressed)-1)//2)
            if (side,count)!=(row.side,row.trips):raise ValueError(('Visit reconstruction',yr,t,side,count,row.side,row.trips))
            for k in (1,2):
                sig=compressed[2*k] if len(compressed)>2*k else -1
                if sig!=getattr(row,'return'+str(k)):raise ValueError('Return timestamp')
                st,cash=raw_trade(v,sig,side,lo,hi,end,reason);pnl=getattr(row,'net_'+str(k))
                if st!=getattr(row,'status_'+str(k)) or not np.isclose(cash,pnl,atol=1e-8,rtol=0,equal_nan=True):raise ValueError(('Order mismatch',yr,t,k,st,cash,pnl))
                if np.isfinite(cash):worst=max(worst,abs(cash-pnl));trades+=1
            total+=1
    write_json(root/'raw_audit.json',dict(status='PASS',audited_episodes=total,every_two_trip_episode=twos,known_order_audits=trades,
        largest_cash_difference=worst,source=sha256(root/'complete.json'),code=sha256(Path(__file__))))


if __name__=='__main__':main()
