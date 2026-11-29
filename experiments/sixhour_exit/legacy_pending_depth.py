"""Check whether published fills still awaiting C/M alter the apparent two-contract sweep."""
import argparse
import json
import numpy as np
import pandas as pd
from numba import njit,types
from numba.typed import Dict
from spectrum.market import queue
from .legacy_depth import ROOT,DAYS,top_two
from .passive import sources,NS

TRIPLE=types.UniTuple(types.int64,3)
DEST=ROOT/'pending_facts'


@njit(cache=True)
def bump(levels,loc,delta):
    if delta!=0:
        size=levels.get(loc,0)+delta
        if size>0:levels[loc]=size
        else:
            assert size==0
            if loc in levels:del levels[loc]


@njit(cache=True)
def effective_at(action,side,price,size,ids,targets):
    orders=Dict.empty(types.int64,TRIPLE);levels=Dict.empty(types.int64,types.int64)
    out=np.full((len(targets),6),-1,np.int64);k=0
    for i in range(targets[-1]+1):
        a=action[i];oid=ids[i]
        if a==82:orders.clear();levels.clear()
        elif a==65 or a==67 or a==77:
            if oid in orders:
                old,qty,pending=orders[oid];removed=min(qty,size[i]) if a==67 else qty;settle=min(removed,pending)
                bump(levels,old,-removed+settle)
                if qty>removed:orders[oid]=(old,qty-removed,pending-settle)
                else:del orders[oid]
            if a!=67 and size[i]>0 and (side[i]==66 or side[i]==65):
                loc=price[i] if side[i]==66 else -price[i];orders[oid]=(loc,size[i],0);bump(levels,loc,size[i])
        elif a==70 and oid in orders:
            loc,qty,pending=orders[oid];sd=66 if loc>0 else 65
            if side[i]==sd and price[i]==abs(loc):
                reported=min(size[i],max(qty-pending,0));bump(levels,loc,-reported);orders[oid]=(loc,qty,pending+reported)
        if i==targets[k]:
            bid,ask,bs,az,bid2,ask2=top_two(levels)
            out[k,0]=bid;out[k,1]=ask;out[k,2]=bs;out[k,3]=az;out[k,4]=bid2;out[k,5]=ask2;k+=1
            if k==len(targets):break
    return out


def one(d,raw):
    x=pd.read_parquet(DAYS/(d+'.parquet'));base=x.sell_known&x.buy_known;ordinals=x.loc[base,'raw_ordinal'].to_numpy()
    result=x[['day','available_ms','quote_ns','buy_known','sell_known','buy_vwap_2','sell_vwap_2','ask_size_1','bid_size_1','ask_1','bid_1']].copy()
    for n in ('buy_effective_2','sell_effective_2','first_ask_effective','first_bid_effective','effective_bid_lots','effective_ask_lots'):
        result[n]=np.nan
    if len(ordinals):
        cut,inv=np.unique(ordinals,return_inverse=True);snap=effective_at(raw['action'],raw['side'],raw['price'],raw['size'],raw['order_id'],cut)[inv]
        assert np.array_equal(raw['ts'][ordinals],x.loc[base,'quote_ns']) and ((raw['flags'][ordinals]&128)!=0).all()
        for side,idx,key in [('buy',1,'ask'),('sell',0,'bid')]:
            b=snap[:,idx];b2=snap[:,idx+4];known=(b>0)&(b2>0);avg=np.where(known,(b+b2)/(2*NS),np.nan)
            result.loc[base,side+'_effective_2']=avg;result.loc[base,'first_'+key+'_effective']=np.where(b>0,b/NS,np.nan)
            result.loc[base,'effective_'+key+'_lots']=snap[:,idx+2]
            outward=1 if side=='buy' else -1
            if np.any(known):assert (outward*(avg[known]-x.loc[base,side+'_vwap_2'].to_numpy()[known])>=-1e-7).all()
    file=DEST/'days'/(d+'.parquet');temp=file.with_suffix('.partial');result.to_parquet(temp,index=False);temp.replace(file)


def run(scope):
    (DEST/'days').mkdir(parents=True,exist_ok=True);src=sources()
    if scope=='pilot':
        checks=['2026-06-05','2026-06-30','2026-07-01','2026-07-03','2026-07-16','2026-07-22','2026-09-02','2026-09-04','2026-09-07','2026-09-10']
    else:checks=sorted(p.stem for p in DAYS.glob('*.parquet') if scope=='all' or p.stem>='2026-06-01')
    assert all((DAYS/(d+'.parquet')).exists() for d in checks)
    groups={}
    for d in checks:
        if (DEST/'days'/(d+'.parquet')).exists():continue
        r=src[d];groups.setdefault((r['archive'],r['member']),[]).append(r)
    for (archive,member),items in groups.items():
        keys={r['key']:r['day'] for r in items};req=[{k:r[k] for k in ['key','route','first_ordinal','last_ordinal','records']} for r in items]
        for key,raw in queue.capture_tapes(archive,member,req,block_records=262144):
            one(keys[key],raw);print(keys[key],flush=True)
    f=pd.concat([pd.read_parquet(DEST/'days'/(d+'.parquet')) for d in checks],ignore_index=True);f['any_change']=False;stats={}
    for s,k in [('sell','bid'),('buy','ask')]:
        ok=f[s+'_known']&f[s+'_effective_2'].notna();delta=((f[s+'_effective_2']-f[s+'_vwap_2'])*(1 if s=='buy' else -1)).round(6)
        changed=ok&delta.gt(1e-8);f['any_change']|=changed
        stats[s]=dict(known=int(ok.sum()),changed_price1=int((f['first_'+k+'_effective']-f[k+'_1']).abs().gt(1e-8).sum()),
            changed_price2=int(changed.sum()),changed_top_lots=int((ok&f['effective_'+k+'_lots'].ne(f[k+'_size_1'])).sum()),
            lack_second_after_reported_fill=int((f[s+'_known']&~ok).sum()),max_excess=delta.max(),sum_two_contract_excess=float(2*delta.sum()))
    f[f.any_change].to_csv(DEST/(scope+'_changes.csv'),index=False)
    (DEST/(scope+'_summary.json')).write_text(json.dumps(dict(dates=checks,clocks=len(f),sides=stats),indent=2))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scope',choices=['pilot','late','all'],default='pilot');run(a.parse_args().scope)
