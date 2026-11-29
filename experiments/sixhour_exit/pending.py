"""At 15 seconds, decide about an actual still-pending FIFO order and its existing priority."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from .passive import DEST,DAYS,NS,LAT,tape,index_at,exit_after_fill

ROOT=DEST/'pending';QDIR=ROOT/'days'


def one(day):
    f=pd.read_parquet(DAYS/(day+'.parquet'));short=f[f.ttl==15].copy();long=f[f.ttl==60].set_index(['id','depth'])
    data=tape(day);raw,t,b,a,seg=data;rows=[]
    for r in short.itertuples():
        z=long.loc[(r.id,r.depth)];clock=r.arrival+15*NS
        rec=dict(id=r.id,day=r.day,split=r.split,side=r.side,method_depth=r.depth,signal=r.signal,prob=r.prob,kind=r.kind,clock=r.clock,
                 decision_ns=clock,deadline=r.deadline,limit=r.limit,eligible=False,race=False,forward_uncertain=False,
                 geometry_near=False,impulse=False,market=r.market,market_end=r.market_end,market_status=r.market_status)
        for name in ('cancel','keep','cross'):
            rec[name]=r.pnl;rec[name+'_end']=r.end;rec[name+'_status']=r.status
        if (r.status=='post_reject' or 0<=r.fill<=clock or r.cancel_request<clock or 0<=r.first_contact<=clock or clock>=r.deadline-LAT):
            rows.append(rec);continue
        i=index_at(raw,t,seg,r.arrival);j=index_at(raw,t,seg,clock)
        if min(i,j)<0 or seg[i]!=seg[j]:rows.append(rec);continue
        # A rare raw-queue censor without a visible timestamp cannot be asserted as an observed live state.
        if r.queue_status in (3,4) and r.status=='unresolved':
            rec['forward_uncertain']=True;rows.append(rec);continue
        own=(b[j] if r.side==1 else a[j])/10.;cross=(a[j] if r.side==1 else b[j])/10.;spread=(a[j]-b[j])/10.
        away=r.side*(own-r.limit);room=r.side*(r.center-cross)-.5
        last=index_at(raw,t,seg,clock-5*NS);move=np.nan;eff=np.nan;visited=np.nan
        if last>=0 and seg[last]==seg[j]:
            cuts=clock-np.arange(5,-1,-1)*NS;k=np.searchsorted(t,cuts,'right')-1;s=(a[k]+b[k])/20.;move=r.side*(s[-1]-s[0]);eff=move/max(.05,np.abs(np.diff(s)).sum())
            tt=np.r_[clock-5*NS,t[last+1:j+1],clock];prices=(b[last:j+1] if r.side==1 else a[last:j+1])/10.;visited=np.diff(tt)[np.isclose(prices,r.limit,atol=1e-8,rtol=0)].sum()/(5*NS)
        rec.update(eligible=True,spread=spread,away=away,room=room,move=move,eff=eff,visited=visited,prior_spread=r.post_spread,
            minutes_left=(r.deadline-clock)/60e9,level_ahead_at_placement=r.ahead,geometry_near=abs(away)<=spread+1e-8,
            impulse=away>spread+1e-8 and room>=2*spread-1e-8 and move>0,
            keep=z.pnl,keep_end=int(z.end),keep_status=z.status)
        if 0<=r.fill<=r.cancel_effective:
            rec['race']=True;rows.append(rec);continue
        if r.status=='unresolved' or (0<=r.first_contact<=r.cancel_effective) or r.cancel_effective+LAT>=r.deadline:
            rows.append(rec);continue
        arrive=r.cancel_effective+LAT;k=index_at(raw,t,seg,arrive)
        if k<j or seg[k]!=seg[j]:rec.update(cross=np.nan,cross_end=-1,cross_status='unresolved');rows.append(rec);continue
        paid=(a[k] if r.side==1 else b[k])/10.;stale=0<=r.first_contact<=arrive
        cash,end,reason=exit_after_fill(data,arrive,paid,r.side,r.center,r.deadline,stale)
        rec.update(cross=cash,cross_end=end,cross_status='filled',cross_price=paid,cross_time=arrive,cross_reason=reason);rows.append(rec)
    tab=pd.DataFrame(rows);path=QDIR/(day+'.parquet');temp=path.with_suffix('.partial');tab.to_parquet(temp,index=False);temp.replace(path)


def run(stage):
    QDIR.mkdir(parents=True,exist_ok=True);m=json.loads((DEST/'protocol.json').read_text());days=m['all_dates']
    if stage=='available':days=[d for d in days if (DAYS/(d+'.parquet')).exists()]
    days=[d for d in days if not (QDIR/(d+'.parquet')).exists()]
    with ThreadPoolExecutor(2) as pool:list(pool.map(one,days))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('full','available'),default='full');run(p.parse_args().stage)
