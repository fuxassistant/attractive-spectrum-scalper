"""Ordered, published, sustained POI visits in the past hour of the stop command."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from numba import njit
from threadpoolctl import threadpool_limits
from experiments.small_take_player.inputs import folder
from .gru_stop_runtime import ROOT as RUNTIME,CANON,BASE,CLOCK,TREND,BRICKS,LEVEL
from .gru_stop_state import BASIC,CONTEXT,TAPE,NS
from .gru_management import eligible_births,read_births
from .gru_stop_fit import forecasts
from .passive import DEST

ROOT=RUNTIME/'mosaic';COLUMNS=['seconds','count','distinct','repeats','since','last_distance','leg1','leg2','leg3','time1','time2','time3','amplitude_change','time_change','same_way','advance3']


@njit(cache=True,nogil=True)
def visits(t,mid,published,lowest,min_step):
    times=np.empty(len(t),np.int64);bins=np.empty(len(t),np.int64);n=0;prev=-999999;duration=0
    for i in range(len(t)):
        central=int(np.floor(2*mid[i]+.5));best=-999999;error=1e6
        for b in range(central-1,central+2):
            k=b-lowest
            if k<0 or k>=len(published) or published[k]>t[i]:continue
            dist=abs(mid[i]-.5*b)
            if dist<=.5+1e-8 and dist<error-1e-8:best=b;error=dist
        if best<0:prev=best;duration=0;continue
        if prev!=best or (i>0 and t[i]!=t[i-1]+NS):duration=1
        else:duration+=1
        prev=best
        if duration==5 and (n==0 or abs(.5*(best-bins[n-1]))>=min_step-1e-8):times[n]=t[i];bins[n]=best;n+=1
    return times[:n],bins[:n]


def scan(pair,births,examples):
    day,part=pair;market=folder(day) if day!='2026-07-03' else BASE.parent.parent/'sixhour_flow/july03/map'/day
    q=pd.read_parquet(market/'seconds.parquet',columns=['t','seg','bid','ask']);t=q.t.to_numpy();seg=q.seg.to_numpy();mid=(q.bid.to_numpy()+q.ask.to_numpy())/2.
    bday=eligible_births(day,part.symbol.iat[0],births);out=[];sample=[];sources={}
    for bank in ('clock','shift'):
        past=bday[bday.bank.eq(bank)].groupby('bin').published.min()
        if past.empty:sources[bank]=(0,np.full(1,np.iinfo(np.int64).max,np.int64));continue
        low=int(past.index.min());latest=np.full(int(past.index.max())-low+1,np.iinfo(np.int64).max,np.int64);latest[past.index.to_numpy(dtype=int)-low]=past.to_numpy(dtype='int64');sources[bank]=(low,latest)
    for r in part.itertuples():
        rec=dict(entry=r.entry);i=t.searchsorted(r.now,'right')-1
        if i<0 or seg[i]<0 or r.now-t[i]>=NS:out.append(rec);continue
        left=t.searchsorted(r.now-3600*NS,'right');mismatch=np.flatnonzero(seg[left:i+1]!=seg[i]);start=left+mismatch[-1]+1 if len(mismatch) else left
        tt=t[start:i+1];prices=mid[start:i+1];values=tt/NS
        for bank,(low,publication) in sources.items():
            name='m_'+bank+'_';tm,bb=visits(tt,prices,publication,low,max(1.,r.scale/2));n=len(bb);centers=.5*bb;fields=dict(seconds=np.log1p(len(tt)),count=np.log1p(n),distinct=np.log1p(len(np.unique(bb))),repeats=np.log1p(n-len(np.unique(bb))))
            if n:
                assert (publication[bb-low]<=tm).all() and (tm<=r.now).all();fields.update(since=np.log1p((r.now-tm[-1])/NS),last_distance=r.side*(prices[-1]-centers[-1])/r.scale)
            leg=r.side*np.diff(centers)/r.scale;seconds=np.diff(tm)/NS
            for num in range(1,min(3,len(leg))+1):fields['leg'+str(num)]=leg[-num];fields['time'+str(num)]=np.log1p(seconds[-num])
            if len(leg)>=2:fields.update(amplitude_change=np.log(abs(leg[-1]/leg[-2])),time_change=np.log(seconds[-1]/seconds[-2]),same_way=float(leg[-1]*leg[-2]>0))
            if len(leg)>=3:fields['advance3']=leg[-3:].sum()
            rec.update({name+k:v for k,v in fields.items()})
            if r.entry in examples:
                for stamp,bin_id in zip(tm,bb):sample.append(dict(day=day,entry=r.entry,at=r.now,bank=bank,when=stamp,center=.5*bin_id,published=publication[bin_id-low]))
        out.append(rec)
    return out,sample


def run():
    ROOT.mkdir(exist_ok=True);s=pd.read_parquet(CANON/'states.parquet');src=pd.read_parquet(BASE/'paths.parquet',columns=['entry','symbol']);f=s.merge(src,on='entry');archive=json.loads((DEST/'protocol.json').read_text())['all_dates'];births=read_births(archive)
    cases=json.loads((CANON.parent/'visual/selection.json').read_text(encoding='utf8'));examples={x['entry'] for x in cases}
    with ThreadPoolExecutor(2) as pool:blocks=list(pool.map(lambda v:scan(v,births,examples),f.groupby('day')))
    fields=pd.DataFrame([r for rows,_ in blocks for r in rows]);e=pd.DataFrame([r for _,sample in blocks for r in sample]);e.to_parquet(ROOT/'example_visits.parquet',index=False);fields.to_parquet(ROOT/'features.parquet',index=False)
    x=s.merge(fields,on='entry',validate='one_to_one').merge(pd.read_parquet(RUNTIME/'features.parquet'),on='entry',validate='one_to_one');base=BASIC+CONTEXT+TAPE+CLOCK+TREND+BRICKS
    views=[('real_sequence',base+['real_'+c for c in LEVEL]+['m_clock_'+k for k in COLUMNS]),('shift_sequence',base+['shift_'+c for c in LEVEL]+['m_shift_'+k for k in COLUMNS])]
    p=forecasts(x,pd.read_csv(BASE/'calendar.csv').day.to_list(),views=views);p.to_parquet(ROOT/'forecasts.parquet',index=False)
    (ROOT/'coverage.json').write_text(json.dumps(dict(states=len(fields),hour_support=int(fields.m_clock_seconds.notna().sum()),has_one_visit=int(fields.m_clock_since.notna().sum()),
           has_four_visits=int(fields.m_clock_advance3.notna().sum()),median_accepted_visits=float(np.expm1(fields.m_clock_count).median()),
           median_support_seconds=float(np.expm1(fields.m_clock_seconds).median()),causal_publication_and_confirmation_checked=True,examples=len(examples)),indent=2))


if __name__=='__main__':
    with threadpool_limits(1):run()
