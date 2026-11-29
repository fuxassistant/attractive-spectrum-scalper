"""Exact one-lot FIFO entry against the 4-away, 2-back return signal on GC."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from spectrum.market import queue
from .paths import OUT,BASE,NS,LAT,tape,index_at,catalog,load_entries

ROOT=Path(__file__).resolve().parents[2];ARCH=ROOT/'data/derived/full_mbo_v1';DEST=OUT/'passive';DAYS=DEST/'days'
DEPTH=(0.,.5,1.);TTLS=(15,60)


def sources():
    hist=catalog();manifest=json.loads((ARCH/'manifest.json').read_text());config=json.loads((ARCH/'run_config.json').read_text())
    members={x['key']:x for x in config['members']};histories={}
    for rec in manifest['captures']:
        en=rec['entry'];day=en['selection']['date']
        if day not in hist or en['selection']!=hist[day]:continue
        m=members[en['member_key']];histories[day]=dict(day=day,archive=m['archive'],member=m['member'],sha256=m['sha256'],
            key=rec['key'],first_ordinal=en['first_ordinal'],last_ordinal=en['last_ordinal'],route=en['route'],records=en['records'])
    assert len(histories)==len(hist)
    extra=json.loads((OUT.parent/'sixhour_forward/inputs/contract_census.json').read_text())
    for r in extra:
        day=r['date'];rec=json.loads((OUT.parent/'poi_stall_transfer/map'/day/'market_receipt.json').read_text());assert r['matches_cache'] and rec['route']==r['route']
        histories[day]=dict(day=day,archive=str(ROOT/rec['archive']),member=rec['member'],sha256=rec['sha256'],key=day,
            first_ordinal=0,last_ordinal=rec['input_count']-1,route=rec['route'],records=rec['route_count'])
    return histories


def signals():
    hist=load_entries().query('cap==4')
    sp=OUT.parent/'sixhour_forward';s=pd.read_parquet(sp/'inputs/decisions.parquet').query("bank=='clock'")
    q=pd.read_parquet(sp/'inputs/frozen_scores.parquet')[['id','geometry']].rename(columns={'geometry':'prob'})
    orders=pd.read_parquet(sp/'outcomes/orders.parquet').query("bank=='clock' and gap==0 and cap==4")
    extra=orders.merge(s[['id','clock','kind','side','signal','center','deadline_ns']],on='id',validate='one_to_one').merge(q,on='id',validate='many_to_one').assign(split='sept')
    fields=['id','day','split','clock','kind','side','signal','center','deadline_ns','prob','pnl','end','status']
    return pd.concat([hist[fields],extra[fields]],ignore_index=True)


def pilot_dates(days):
    d=pd.Series(pd.to_datetime(sorted(days)));week=d.dt.to_period('W-SUN').dt.start_time;counts=week.value_counts();good=counts[counts>=4].index
    rng=np.random.default_rng(20261130);result={x.strftime('%Y-%m-%d') for x in d[d>pd.Timestamp('2026-09-01')]};chosen=[]
    for start,end in [('2025-10-01','2025-12-31'),('2026-01-01','2026-03-31'),('2026-04-01','2026-05-31'),('2026-06-01','2026-08-31')]:
        choices=sorted(x for x in good if pd.Timestamp(start)<=x and x+pd.Timedelta(days=4)<=pd.Timestamp(end));pick=choices[rng.integers(len(choices))]
        result.update(d[week.eq(pick)].dt.strftime('%Y-%m-%d'));chosen.append(str(pick.date()))
    return sorted(result),chosen


def through_expiry(feed,end):
    """Prove the capture continues after an expiry, even on a sparse trading tape."""
    times=feed['ts'];after=times.searchsorted(end,'right')
    stop=times.searchsorted(times[after],'right') if after<len(times) else len(times)
    return {key:values[:stop] for key,values in feed.items()}


@njit(nogil=True)
def first_contact(data,signal,until,center):
    raw,t,b,a,seg=data;i=index_at(raw,t,seg,signal)
    if i<0:return -1
    for k in range(i,np.searchsorted(t,until,'left')):
        if seg[k]!=seg[i]:break
        if abs((b[k]+a[k])/20.-center)<=.5+1e-8:return max(signal,t[k])
    return -1


@njit(nogil=True)
def exit_after_fill(data,filled,paid,side,center,deadline,stale,stop_distance=4.,lat=LAT):
    raw,t,b,a,seg=data;i=index_at(raw,t,seg,filled)
    if i<0:return np.nan,-1,-1
    trigger=filled if stale else deadline;reason=3 if stale else 0
    if not stale:
        for j in range(i,np.searchsorted(t,deadline)):
            if seg[j]!=seg[i]:return np.nan,-1,-1
            now=max(filled,t[j]);mark=(b[j] if side==1 else a[j])/10.
            if side*(mark-paid)<=-stop_distance+1e-8:trigger=now;reason=2;break
            if abs((b[j]+a[j])/20.-center)<=.5+1e-8:trigger=now;reason=1;break
    out=index_at(raw,t,seg,trigger+lat)
    if out<i or seg[out]!=seg[i]:return np.nan,-1,-1
    return side*((b[out] if side==1 else a[out])/10.-paid),trigger+lat,reason


def panel(day,rows,order_tape,lat=LAT):
    data=tape(day);raw,t,b,a,seg=data
    last=np.flatnonzero((order_tape['flags']&128)!=0);assert len(last) and last[-1]==len(order_tape['ts'])-1,day
    stamps=order_tape['ts'][last];unique=stamps[np.r_[True,stamps[1:]!=stamps[:-1]]]
    assert np.array_equal(unique,raw),(day,len(unique),len(raw))
    grouped=dict(order_tape);grouped['ts']=np.repeat(stamps,np.diff(np.r_[-1,last]))
    del last,stamps,unique
    probes=[];items=[]
    for r in rows.itertuples():
        sig=r.signal;arr=sig+lat;i=index_at(raw,t,seg,sig);j=index_at(raw,t,seg,arr)
        supported=i>=0 and j>=0 and seg[i]==seg[j]
        cash,market_end,market_status=r.pnl,r.end,r.status
        if lat!=LAT:
            from .migration import initial
            cash,market_end,market_status,*_=initial(data,sig,r.side,r.center,r.deadline_ns,lat,0.)
        contact=first_contact(data,sig,min(r.deadline_ns,arr+(max(TTLS)+1)*NS),r.center)
        for depth in DEPTH:
            pxt=int(b[i] if r.side==1 else a[i])-r.side*int(round(depth*10)) if i>=0 else 0
            limit=pxt/10.;reject=supported and (pxt>=a[j] if r.side==1 else pxt<=b[j])
            for ttl in TTLS:
                request=min(arr+ttl*NS,r.deadline_ns-lat,contact if contact>=0 else r.deadline_ns)
                effective=request+lat;anchor=max(arr+1,sig+1)
                record=dict(id=r.id,day=day,split=r.split,side=r.side,kind=r.kind,clock=r.clock,signal=sig,market=cash,
                    market_end=market_end,market_status=market_status,market_entry=(a[j] if r.side==1 else b[j])/10. if supported else np.nan,
                    prob=r.prob,center=r.center,deadline=r.deadline_ns,depth=depth,ttl=ttl,limit=limit,
                    arrival=arr,cancel_request=request,cancel_effective=effective,first_contact=contact,queue_place=anchor,
                    post_spread=(a[i]-b[i])/10. if i>=0 else np.nan,signal_room=r.side*(r.center-(a[i]+b[i])/20.) if i>=0 else np.nan,
                    status='unresolved',proof='none',queue_status=-1,ahead=-1,violations=0,fill=-1,pnl=np.nan,end=-1,exit_status=-1,
                    post1=np.nan,post10=np.nan,market_post1=np.nan,market_post10=np.nan)
                if supported:
                    for sec in (1,10):
                        ti=index_at(raw,t,seg,arr+sec*NS)
                        if ti>=0 and seg[ti]==seg[j]:record['market_post'+str(sec)]=r.side*((b[ti]+a[ti])-(b[j]+a[j]))/20.
                    if reject:record.update(status='post_reject',pnl=0.,end=arr)
                    elif effective<anchor:record.update(status='cancelled',pnl=0.,end=max(arr,effective))
                    else:probes.append((len(items),anchor,r.side,pxt*LAT,effective))
                items.append(record)
    if probes:
        req=np.asarray(probes,np.int64);feed=through_expiry(grouped,req[:,4].max())
        status,when,kind,ahead=queue.probe(feed,req[:,1],req[:,2],req[:,3],req[:,4]);viol=queue.probe.violations.copy()
        queue.check_fill_proofs(feed,req[:,1],req[:,2],req[:,3],status,when)
        for entry,s,stamp,proof,volume,nv in zip(req,status,when,kind,ahead,viol):
            ix,anchor,side,price,end=map(int,entry);r=items[ix];j=index_at(raw,t,seg,r['arrival']);x=index_at(raw,t,seg,int(stamp) if s==queue.FILLED else end)
            r.update(queue_status=int(s),ahead=int(volume),violations=int(nv));valid=x>=0 and seg[x]==seg[j]
            if s==queue.FILLED and valid:
                stale=0<=r['first_contact']<=stamp
                cash,out,why=exit_after_fill(data,int(stamp),r['limit'],side,r['center'],r['deadline'],stale,4.,lat)
                r.update(status='filled',fill=int(stamp),proof=queue.KIND[int(proof)],pnl=cash,end=out,exit_status=why)
                for sec in (1,10):
                    k=index_at(raw,t,seg,int(stamp)+sec*NS)
                    if k>=0 and seg[k]==seg[x]:r['post'+str(sec)]=side*((b[k]+a[k])-(b[x]+a[x]))/20.
            elif s==queue.EXPIRED and valid:r.update(status='cancelled',pnl=0.,end=end)
    out=pd.DataFrame(items)
    assert len(out)==len(rows)*6 and not out.duplicated(['id','depth','ttl']).any()
    return out


def member_job(args):
    group,frame,*override=args;lat,destination=override if override else (LAT,DAYS)
    bykey={r['key']:r for r in group};g=group[0]
    requests=[{k:r[k] for k in ['key','first_ordinal','last_ordinal','route','records']} for r in group]
    for key,raw in queue.capture_tapes(g['archive'],g['member'],requests,block_records=262144):
        date=bykey[key]['day'];result=panel(date,frame[frame.day.eq(date)],raw,lat)
        p=destination/(date+'.parquet');tmp=p.with_suffix('.partial');result.to_parquet(tmp,index=False);tmp.replace(p)
        print(date,len(result),flush=True)
    return len(group)


def run(stage,jobs):
    DAYS.mkdir(parents=True,exist_ok=True);src=sources();f=signals();pilot,weeks=pilot_dates(src)
    assert set(f.day.unique())==set(src)
    requested=set(pilot) if stage=='pilot' else set(src)
    if stage=='remaining':requested-=set(pilot)
    requested={d for d in requested if not (DAYS/(d+'.parquet')).exists()}
    metadata=dict(pilot=pilot,historical_weeks=weeks,all_dates=sorted(src),queue_version=queue.VERSION,
        queue_sha=hashlib.sha256(Path(queue.__file__).read_bytes()).hexdigest(),sources=[src[d] for d in sorted(src)])
    receipt=DEST/'protocol.json'
    if receipt.exists():assert json.loads(receipt.read_text())==metadata
    else:receipt.write_text(json.dumps(metadata,indent=2),encoding='utf8')
    groups={}
    for day in sorted(requested):
        info=src[day];groups.setdefault((info['archive'],info['member']),[]).append(info)
    ordered=sorted(groups.values(),key=lambda v:(v[0]['day']<'2026-09-02',v[0]['day']))
    tasks=[(g,f[f.day.isin([r['day'] for r in g])].copy()) for g in ordered]
    if jobs==1:
        for task in tasks:member_job(task)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures=[pool.submit(member_job,job) for job in tasks]
            for fut in as_completed(futures):fut.result()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('pilot','remaining','full'),default='pilot');ap.add_argument('--jobs',type=int,default=1);args=ap.parse_args();run(args.stage,args.jobs)
