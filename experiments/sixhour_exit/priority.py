"""Reprice an actually working limit to the same price and measure priority loss."""
import json
import numpy as np
import pandas as pd
from spectrum.market import queue
from .passive import DEST,DAYS,NS,LAT,sources,tape,index_at,exit_after_fill,through_expiry
from .pending import QDIR

ROOT=DEST/'priority'


def one(day,cols):
    data=tape(day);raw,t,b,a,seg=data
    last=np.flatnonzero(cols['flags']&128);stamps=cols['ts'][last]
    assert last[-1]==len(cols['ts'])-1 and np.array_equal(np.unique(stamps),raw)
    feed=dict(cols);feed['ts']=np.repeat(stamps,np.diff(np.r_[-1,last]))
    orders=pd.read_parquet(DAYS/(day+'.parquet')).query('ttl==15')
    f=pd.read_parquet(QDIR/(day+'.parquet')).merge(orders[['id','depth','center','first_contact','ahead','post_spread','signal_room','arrival','fill','cancel_effective']],
            left_on=['id','method_depth'],right_on=['id','depth'],validate='one_to_one')
    rows=[];req=[]
    for r in f.itertuples():
        for mode in ('priority_only','resend'):
            # No new causal decision or no successful cancellation means retain old order/cash.
            out=dict(id=r.id,day=day,split=r.split,signal=r.signal,depth=r.depth,eligible=r.eligible,side=r.side,prob=r.prob,
                mode=mode,keep=r.keep,keep_status=r.keep_status,keep_end=r.keep_end,limit=r.limit,old_ahead=r.ahead,new_ahead=-1,
                status=r.cancel_status,end=r.cancel_end,pnl=r.cancel,fill=r.fill,proof='unchanged',posted=False,violations=0)
            rows.append(out)
            if not r.eligible:continue
            if mode=='resend' and (r.race or r.cancel_status=='unresolved' or 0<=r.first_contact<=r.cancel_effective):continue
            arrival=r.decision_ns if mode=='priority_only' else r.cancel_effective+LAT
            if arrival>=r.deadline-LAT:continue
            i=index_at(raw,t,seg,r.decision_ns);j=index_at(raw,t,seg,arrival)
            if i<0 or j<i or seg[i]!=seg[j]:
                out.update(status='unresolved',pnl=np.nan,end=-1,fill=-1,proof='gap');continue
            px=round(r.limit*10);cross=(px>=a[j] if r.side==1 else px<=b[j])
            if mode=='resend' and cross:
                out.update(status='post_reject',pnl=0.,end=arrival,fill=-1,proof='post_reject');continue
            end=min(r.arrival+60*NS+LAT,r.deadline,r.first_contact+LAT if r.first_contact>=0 else r.deadline)
            if end<arrival+1:
                out.update(status='cancelled',pnl=0.,end=max(arrival,end),fill=-1,proof='cancel_before_post');continue
            out.update(posted=True,fill=-1,proof='none',pnl=np.nan,end=-1,status='unresolved')
            req.append((len(rows)-1,arrival+1,r.side,px*100_000_000,end,i,r.center,r.first_contact,r.deadline))
    if req:
        x=np.asarray([v[:5] for v in req],np.int64)
        part=through_expiry(feed,x[:,4].max())
        status,stamp,kind,ahead=queue.probe(part,x[:,1],x[:,2],x[:,3],x[:,4]);viol=queue.probe.violations.copy()
        queue.check_fill_proofs(part,x[:,1],x[:,2],x[:,3],status,stamp)
        for probe,s,when,k,vol,nv in zip(req,status,stamp,kind,ahead,viol):
            ix,anchor,side,_,end,i,center,contact,deadline=probe;out=rows[ix]
            out.update(new_ahead=int(vol),violations=int(nv))
            j=index_at(raw,t,seg,int(when) if s==queue.FILLED else end)
            if j<i or seg[i]!=seg[j]:continue
            if s==queue.EXPIRED:out.update(status='cancelled',pnl=0.,end=end,proof='expired')
            if s==queue.FILLED:
                cash,final,reason=exit_after_fill(data,int(when),out['limit'],side,center,deadline,0<=contact<=when)
                out.update(status='filled',pnl=cash,end=final,fill=int(when),proof=queue.KIND[int(k)])
    path=ROOT/'days'/(day+'.parquet');temp=path.with_suffix('.partial')
    pd.DataFrame(rows).to_parquet(temp,index=False);temp.replace(path)


def run():
    (ROOT/'days').mkdir(parents=True,exist_ok=True);src=sources();meta=json.loads((DEST/'protocol.json').read_text())
    dates=[d for d in meta['all_dates'] if not (ROOT/'days'/(d+'.parquet')).exists()]
    missing=[d for d in dates if not (QDIR/(d+'.parquet')).exists()]
    if missing:raise FileNotFoundError('Pending decisions still need completion on '+str(len(missing))+' dates')
    groups={}
    for d in dates:
        r=src[d];groups.setdefault((r['archive'],r['member']),[]).append(r)
    for (file,member),items in sorted(groups.items(),key=lambda it:(it[1][0]['day']<'2026-09-02',it[1][0]['day'])):
        req=[{k:r[k] for k in ['key','first_ordinal','last_ordinal','route','records']} for r in items];key={r['key']:r['day'] for r in items}
        for ident,tape_data in queue.capture_tapes(file,member,req,block_records=262144):
            one(key[ident],tape_data);print(key[ident],flush=True)


if __name__=='__main__':run()
