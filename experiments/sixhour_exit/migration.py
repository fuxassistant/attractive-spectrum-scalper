"""Publish one replacement zone during an underwater return attempt; evaluate subsequent actions."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from numba import njit

from .paths import OUT, BASE, LAT, NS, tape, index_at, load_entries, catalog, read_births, eligible_births, select_poi

DEST=OUT/'migration'
CASES={'native100':(LAT,0.),'native500':(5*LAT,0.),'wide500':(5*LAT,.25)}
ARMS=('old','close','monitor','back','reverse','either','runner','clock')


@njit(nogil=True)
def quote(b,a,i,side,enter,widen):
    further=widen*(a[i]-b[i])
    if side==1:return (a[i]+further if enter else b[i]-further)/10.
    return (b[i]-further if enter else a[i]+further)/10.


@njit(nogil=True)
def initial(data,signal,side,old,deadline,lat,w):
    raw,t,b,a,seg=data
    i=index_at(raw,t,seg,signal);j=index_at(raw,t,seg,signal+lat)
    if i<0 or j<i or seg[i]!=seg[j] or signal+lat>=deadline:return np.nan,-1,-1,np.nan,-1,-1
    px=quote(b,a,j,side,True,w);trigger=deadline;reason=0
    for k in range(i,np.searchsorted(t,deadline)):
        if seg[k]!=seg[j]:return np.nan,-1,-1,px,j,t[k]
        stamp=max(t[k],signal)
        if k>=j and side*(quote(b,a,k,side,False,w)-px)<=-4+1e-8:
            trigger=max(stamp,signal+lat);reason=2;break
        if abs((b[k]+a[k])/20.-old)<=.5+1e-8:
            trigger=max(stamp,signal+lat);reason=1;break
    ii=index_at(raw,t,seg,trigger+lat)
    if ii<j or seg[ii]!=seg[j]:return np.nan,-1,-1,px,j,trigger
    return side*(quote(b,a,ii,side,False,w)-px),trigger+lat,reason,px,j,trigger


@njit(nogil=True)
def discover(data,grid,ids,bins,fill,until,side,old,paid,w,acceptance=True):
    raw,t,b,a,seg=data
    for g in range(np.searchsorted(grid,fill+30*NS),np.searchsorted(grid,until)):
        if g<29 or ids[g-29]<0 or ids[g]<0:continue
        j=ids[g]
        if seg[ids[g-29]]!=seg[j]:continue
        sl=bins[g-29:g+1];low=sl.min();high=sl.max()
        if high-low>400:continue
        count=np.bincount(sl-low,minlength=high-low+1);winner=count.argmax()
        if acceptance and count[winner]<10:continue
        center=(low+winner)*.5
        if not acceptance:center=bins[g]*.5
        window=ids[g-29:g+1]
        near=np.count_nonzero(np.abs((a[window]+b[window])/20.-center)<=.5+1e-8)
        if acceptance and near<20:continue
        spread=(a[j]-b[j])/10.
        if abs((a[j]+b[j])/20.-center)>.5+1e-8 or abs(old-center)<2-1e-8:continue
        if side*(center-paid)>-spread+1e-8 or side*(quote(b,a,j,side,False,w)-paid)>=0:continue
        return int(grid[g]),center,int(count[winner]),near
    return -1,np.nan,0,0


@njit(nogil=True)
def confirmation(data,grid,ids,live,deadline,center,lat,w):
    raw,t,b,a,seg=data
    base=index_at(raw,t,seg,live)
    if base<0:return -1,0,live,-1
    prev=0
    for k in range(np.searchsorted(grid,live,'right'),np.searchsorted(grid,deadline-lat)):
        j=ids[k];now=grid[k]
        if j<0 or seg[j]!=seg[base]:return -1,0,now,-1
        buy=(b[j]-w*(a[j]-b[j]))/10.>=center+1-1e-8
        sell=(a[j]+w*(a[j]-b[j]))/10.<=center-1+1e-8
        sign=int(buy)-int(sell)
        if sign and sign==prev:return int(now),sign,int(now),1
        prev=sign
    return -1,0,deadline,0


@njit(nogil=True)
def child(data,stamp,side,center,target,deadline,gap,lat,w,mode):
    raw,t,b,a,seg=data
    k=index_at(raw,t,seg,stamp);j=index_at(raw,t,seg,stamp+lat)
    if min(j,k)<0 or seg[j]!=seg[k]:return np.nan,-1,-1
    paid=quote(b,a,j,side,True,w);floor=side*center;trigger=deadline;reason=0
    for z in range(j,np.searchsorted(t,deadline)):
        if seg[z]!=seg[j]:return np.nan,-1,-1
        mark=side*quote(b,a,z,side,False,w)
        if mode!=2 and mark<=floor+1e-8:trigger=max(stamp+lat,t[z]);reason=2;break
        if mode==0 and mark>=side*target-1e-8:trigger=max(stamp+lat,t[z]);reason=1;break
        if mode==1:floor=max(floor,mark-gap)
    z=index_at(raw,t,seg,trigger+lat)
    if z<j or seg[z]!=seg[j]:return np.nan,-1,-1
    return .5*side*(quote(b,a,z,side,False,w)-paid),trigger+lat,reason


def day_block(day,g,births,acceptance=True):
    data=tape(day);raw,t,b,a,seg=data
    tick_start=(g.signal.min()//NS)*NS;end=g.deadline_ns.max()
    grid=np.arange(tick_start,end+NS,NS,dtype=np.int64);ids=np.searchsorted(t,grid,'right')-1
    last_raw=np.searchsorted(raw,grid,'right')-1
    valid=(ids>=0)&(last_raw>=0)&(grid<=raw[-1])&(grid-raw[last_raw]<=15*NS)&(seg[ids]>=0)
    ids=np.where(valid,ids,-1);bins=np.floor((a[ids]+b[ids])/10.+.5).astype(np.int64)
    visible=eligible_births(day,g.symbol.iloc[0],births);rows=[]
    for r in g.itertuples():
        for scenario,(lat,widen) in CASES.items():
            if not acceptance and scenario!='native100':continue
            old,end,reason,paid,j,trigger=initial(data,r.signal,r.side,r.center,r.deadline_ns,lat,widen)
            base=dict(id=r.id,day=day,split=r.split,scenario=scenario,side=r.side,signal=r.signal,deadline=r.deadline_ns,
                prob=r.prob,old_status=reason,old_px=paid,old_center=r.center,published=-1,confirmation=-1,
                direction=0,no_next=False,loss_of_book=False,new_center=np.nan,separation=np.nan,target=np.nan,
                target_pub=-1,source='',parent_ref=r.pnl,parent_ref_end=r.end)
            for arm in ARMS:base[arm]=old;base[arm+'_end']=end
            if j<0 or trigger<=r.signal+lat+30*NS:rows.append(base);continue
            born,center,modal,near=discover(data,grid,ids,bins,r.signal+lat,trigger,r.side,r.center,paid,widen,acceptance)
            if born<0:rows.append(base);continue
            bi=index_at(raw,t,seg,born);bi_fill=index_at(raw,t,seg,born+lat)
            if bi_fill<bi or seg[bi_fill]!=seg[bi]:
                for arm in ARMS[1:]:base[arm]=np.nan;base[arm+'_end']=-1
                base.update(published=born,loss_of_book=True);rows.append(base);continue
            cash=r.side*(quote(b,a,bi_fill,r.side,False,widen)-paid)
            for arm in ARMS[1:]:base[arm]=cash;base[arm+'_end']=born+lat
            stamp,sign,released,flag=confirmation(data,grid,ids,born+lat,r.deadline_ns,center,lat,widen)
            base.update(published=born,new_center=center,modal_seconds=modal,near_seconds=near,
                separation=abs(center-r.center),confirmation=stamp,direction=sign,loss_of_book=flag<0)
            for arm in ARMS[2:]:base[arm+'_end']=released
            if stamp<0:rows.append(base);continue
            ix=index_at(raw,t,seg,stamp)
            entry_view=quote(b,a,ix,sign,True,widen);sp=(a[ix]-b[ix])/10.*(1+2*widen)
            buffer=max(.5,sp);same=sign==r.side
            if same:
                goal=r.center-sign*.5;pub=-1;source='old'
                if sign*(goal-entry_view)<buffer-1e-8:goal=np.nan
            else:
                distinct=visible[(visible.bin*.5-center).abs()>1.+1e-8]
                goal,_,pub,source,_=select_poi(distinct,'clock',stamp,entry_view,sign,buffer)
            base.update(target=goal,target_pub=pub,source=source,no_next=not np.isfinite(goal),
                new_spread=sp,clear=sign*(goal-entry_view),risk_room=sign*(entry_view-center))
            if not np.isfinite(goal):rows.append(base);continue
            sample=ids[max(0,grid.searchsorted(stamp)-300):grid.searchsorted(stamp)+1];gap=max(1.,2*sp)
            if len(sample)==301 and (sample>=0).all() and seg[sample[0]]==seg[sample[-1]]:
                v=(a[sample]+b[sample])/20.;gap=max(gap,np.median([np.ptp(v[h:h+61]) for h in (0,60,120,180,240)]))
            for mode,arm in enumerate(('either','runner','clock')):
                extra,ce,out=child(data,stamp,sign,center,goal,r.deadline_ns,gap,lat,widen,mode)
                base[arm],base[arm+'_end'],base[arm+'_status']=cash+extra,ce,out
                if mode==0:
                    which='back' if same else 'reverse';base[which],base[which+'_end']=cash+extra,ce
            rows.append(base)
    return rows


def run(acceptance=True):
    DEST.mkdir(exist_ok=True)
    past=load_entries().query('cap==4')
    sp=OUT.parent/'sixhour_forward';v=pd.read_parquet(sp/'inputs/decisions.parquet').query("bank=='clock'")
    q=pd.read_parquet(sp/'inputs/frozen_scores.parquet')[['id','geometry']].rename(columns={'geometry':'prob'})
    o=pd.read_parquet(sp/'outcomes/orders.parquet').query("bank=='clock' and gap==0 and cap==4")
    new=o.merge(v[['id','signal','side','center','symbol','deadline_ns']],on='id',validate='one_to_one').merge(q,on='id',validate='one_to_one').assign(split='sept')
    combined=pd.concat([past,new],ignore_index=True)
    days=[*catalog(),*new.day.unique()];births=read_births(days);rows=[]
    with ThreadPoolExecutor(2) as pool:
        for n,block in enumerate(pool.map(lambda pair:day_block(*pair,births,acceptance),combined.groupby('day')),1):
            rows.extend(block)
            if n%50==0:print(n,flush=True)
    f=pd.DataFrame(rows);ref=f[f.scenario=='native100'];assert np.allclose(ref.old,ref.parent_ref,equal_nan=True)
    assert (ref.old_end==ref.parent_ref_end).all();f.to_parquet(DEST/('paths.parquet' if acceptance else 'time_control.parquet'),index=False)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--time-control',action='store_true');run(not ap.parse_args().time_control)
