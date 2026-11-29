"""Strict two-contract native GC market-order VWAP at original M3 execution clocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import numpy as np
import pandas as pd
from numba import njit,types
from numba.typed import Dict
from spectrum.market import queue
from experiments.small_take_player.inputs import book
from .passive import sources
from .paths import OUT,NS,LAT

ROOT=OUT/'legacy_depth';DAYS=ROOT/'days'
SCHEDULE=OUT.parent/'sixhour_lab/legacy/gc_transfer/schedule.parquet'
PAIR=types.UniTuple(types.int64,2)


@njit(cache=True)
def top_two(levels):
    bid=-1;bidnext=-1;ask=-1;asknext=-1;bs=0;az=0
    for loc,qty in levels.items():
        if loc>0:
            if loc>bid:bidnext=bid;bid=loc;bs=qty
            elif loc>bidnext:bidnext=loc
        elif loc<0:
            px=-loc
            if ask<0 or px<ask:asknext=ask;ask=px;az=qty
            elif asknext<0 or px<asknext:asknext=px
    return bid,ask,bs,az,bid if bs>=2 else bidnext,ask if az>=2 else asknext


@njit(cache=True)
def display_at(action,side,price,size,ids,flags,targets):
    """Reconstruct outstanding individual orders and scan actual displayed levels at each cut."""
    orders=Dict.empty(types.int64,PAIR);levels=Dict.empty(types.int64,types.int64)
    out=np.full((len(targets),8),-1,np.int64)
    k=0;snapshot=False;reset=0
    for i in range(targets[-1]+1):
        act=action[i];oid=ids[i]
        if act==82:
            orders.clear();levels.clear();snapshot=bool(flags[i]&32);reset+=1
        if flags[i]&4:snapshot=False
        if act==65 or act==67 or act==77:
            if oid in orders:
                old,qty=orders[oid];change=min(size[i],qty) if act==67 else qty
                left=levels[old]-change
                if left:levels[old]=left
                else:del levels[old]
                if qty>change:orders[oid]=(old,qty-change)
                else:del orders[oid]
            if act!=67 and size[i]>0 and (side[i]==66 or side[i]==65):
                loc=price[i] if side[i]==66 else -price[i];vol=size[i]
                levels[loc]=levels.get(loc,0)+vol;orders[oid]=(loc,vol)
        if i!=targets[k]:continue
        bid,ask,bs,az,bid2,ask2=top_two(levels)
        out[k,0]=bid;out[k,1]=ask;out[k,2]=bs;out[k,3]=az;out[k,4]=bid2;out[k,5]=ask2
        out[k,6]=1 if snapshot else 0;out[k,7]=reset;k+=1
        if k==len(targets):break
    return out


def one(g,raw):
    day=g.day.iat[0];g=g.sort_values('available_ms').reset_index(drop=True);q=book(day)
    t=q.available_ns.to_numpy();when=g.available_ms.to_numpy()*1_000_000+LAT
    last=np.flatnonzero(raw['flags']&128);stamps=raw['ts'][last]
    unique,first=np.unique(stamps,return_index=True);final=np.r_[first[1:]-1,len(stamps)-1];end=last[final]
    assert last[-1]==len(raw['ts'])-1 and np.all(np.diff(stamps)>=0) and np.array_equal(t,unique),day
    k=t.searchsorted(when,'right')-1;valid=g.fill_seg.ge(0).to_numpy();safe=np.clip(k,0,len(t)-1)
    assert np.all((when[valid]>=t[safe[valid]])&(when[valid]-t[safe[valid]]<=15*NS)&(when[valid]<=t[-1]))
    for field,name in [('fill_bid','bid_nano'),('fill_ask','ask_nano')]:
        assert np.array_equal(np.rint(g.loc[valid,field]*NS).astype('int64'),q[name].to_numpy()[safe[valid]])
    for field,name in [('fill_bsize','bid_size'),('fill_asize','ask_size')]:
        assert np.array_equal(g.loc[valid,field],q[name].to_numpy()[safe[valid]])
    snap=np.full((len(g),8),-1,np.int64)
    if valid.any():
        cuts,inv=np.unique(end[safe[valid]],return_inverse=True)
        snap[valid]=display_at(raw['action'],raw['side'],raw['price'],raw['size'],raw['order_id'],raw['flags'],cuts)[inv]
    out=pd.DataFrame(dict(day=day,date=day,symbol=g.symbol,available_ms=g.available_ms,arrival_ns=when,
        quote_ns=np.where(valid,t[safe],-1),raw_ordinal=np.where(valid,end[safe],-1),fill_seg=g.fill_seg,
        dec_seg=g.dec_seg,verified_snapshot=snap[:,6]==1,reset_count=snap[:,7],
        bid_1=g.fill_bid,ask_1=g.fill_ask,bid_size_1=g.fill_bsize,ask_size_1=g.fill_asize))
    supported=valid&(g.dec_seg.to_numpy()>=0)&g.dec_seg.eq(g.fill_seg).to_numpy()
    both=(snap[:,0]==np.rint(g.fill_bid.fillna(-1)*NS).astype('int64'))&(snap[:,1]==np.rint(g.fill_ask.fillna(-1)*NS).astype('int64'))&(snap[:,2]==g.fill_bsize)&(snap[:,3]==g.fill_asize)
    out['book_matches_bbo']=valid&both
    for label,firstprice,second in [('sell','bid_1',4),('buy','ask_1',5)]:
        known=(supported&both&(snap[:,6]==1)&(snap[:,second]>0)).to_numpy()
        why=np.select([~valid,~supported,snap[:,6]!=1,~both,snap[:,second]<=0],['no_quote','decision_fill_gap','reset_or_bad_book','top_mismatch','no_second'],default='known')
        px=np.where(known,snap[:,second]/NS,np.nan)
        out['bid_2nd' if label=='sell' else 'ask_2nd']=px
        out[label+'_vwap_2']=(out[firstprice]+px)/2.;out[label+'_known']=known;out['reason_'+label]=why
    file=DAYS/(day+'.parquet');temp=file.with_suffix('.partial');out.to_parquet(temp,index=False);temp.replace(file)
    print(day,len(out),int(out.sell_known.sum()),int(out.buy_known.sum()),flush=True)


def job(arg):
    records,tab=arg;first=records[0];by={r['key']:r['day'] for r in records}
    req=[{k:r[k] for k in ('key','route','first_ordinal','last_ordinal','records')} for r in records]
    for key,raw in queue.capture_tapes(first['archive'],first['member'],req,block_records=262144):
        day=by[key];one(tab[tab.day.eq(day)],raw)


def run(stage,workers):
    DAYS.mkdir(parents=True,exist_ok=True);f=pd.read_parquet(SCHEDULE);src=sources()
    digest=hashlib.sha256(SCHEDULE.read_bytes()).hexdigest()
    for prior in ROOT.glob('*_receipt.json'):
        if json.loads(prior.read_text())['sha256_schedule']!=digest:raise ValueError('Source schedule differs from existing native depth receipts')
    assert not f.duplicated(['day','available_ms']).any()
    dates=sorted(f.day.unique());assert set(dates)<=set(src)
    if stage=='late':dates=[d for d in dates if d>='2026-06-01']
    elif stage=='early':dates=[d for d in dates if d<'2026-06-01']
    groups={}
    for d in dates:
        if (DAYS/(d+'.parquet')).exists():continue
        r=src[d];groups.setdefault((r['archive'],r['member']),[]).append(r)
    items=sorted(groups.values(),key=lambda g:(g[0]['day']<'2026-06-01',g[0]['day']<'2026-09-02',g[0]['day']))
    tasks=[(g,f[f.day.isin([r['day'] for r in g])].copy()) for g in items]
    if workers<=1:
        for task in tasks:job(task)
    else:
        with ProcessPoolExecutor(workers) as pool:list(pool.map(job,tasks))
    sources_all=sorted(f.day.unique())
    if all((DAYS/(d+'.parquet')).exists() for d in sources_all):
        all_rows=pd.concat([pd.read_parquet(DAYS/(d+'.parquet')) for d in sources_all],ignore_index=True)
        target=ROOT/'schedule_depth.parquet';temp=target.with_suffix('.partial');all_rows.to_parquet(temp,index=False);temp.replace(target)
    proof=dict(stage=stage,dates=len(dates),sha256_schedule=digest)
    (ROOT/(stage+'_receipt.json')).write_text(json.dumps(proof,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('late','early','full'),default='late');p.add_argument('--jobs',type=int,default=1)
    args=p.parse_args();run(args.stage,args.jobs)
