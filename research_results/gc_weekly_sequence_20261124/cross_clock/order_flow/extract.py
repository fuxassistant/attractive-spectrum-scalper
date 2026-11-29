"""Read original 3 monthly DBN streams once, retain only short windows and exact prior order state."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit,types
from numba.typed import Dict
HERE=Path(__file__).resolve().parent;CROSS=HERE.parent;RUN=CROSS.parent;ROOT=RUN.parents[1]
sys.path.insert(0,str(ROOT))
from spectrum.market.source import DbnSource
NS=10**9;DAY=86400*NS
VALUE=types.UniTuple(types.int64,3)
FIELDS=['ordinal','recv','order_id','action','side','price','size','flags','prior_side','prior_price','prior_size','accepted']


@njit
def track(book,oid,actions,sides,prices,sizes,flags,rows,keep):
    # Exact source-order lifecycle for the chosen route; only requested rows materialized.
    n=int(keep.sum());out=np.empty((n,4),np.int64);j=0
    for i in range(len(oid)):
        k=oid[i];ac=actions[i];side=np.int64(sides[i]);price=prices[i];size=np.int64(sizes[i])
        prior=(np.int64(0),np.int64(0),np.int64(0))
        if k in book:prior=book[k]
        old=prior[2];accept=1
        if ac==82:book.clear() # reset
        elif ac in (65,67,77): # add, decrement, modify
            if flags[i]&64:accept=0
            elif ac==65:
                if old or size<=0:accept=0
                else:book[k]=(side,price,size)
            elif ac==67:
                if old==0:accept=0
                else:
                    left=max(0,old-size)
                    if size>old:accept=0
                    if left>0:book[k]=(prior[0],prior[1],left)
                    else:del book[k]
            elif ac==77:
                if size<=0:
                    if old>0:del book[k]
                    else:accept=0
                else:book[k]=(side,price,size)
        if keep[i]:
            out[j,0]=prior[0];out[j,1]=prior[1];out[j,2]=old;out[j,3]=accept;j+=1
    return out


def select():
    d=pd.read_parquet(CROSS/'late/states.parquet',columns=['origin_id','utc_date','signal_ns','segment_start','fold_id'])
    raw=json.loads((ROOT/'data/derived/full_mbo_v1/manifest.json').read_text())['captures']
    lookup={r['entry']['selection']['date']:r for r in raw if r['status']=='COMPLETE' and not r['entry']['selection']['context_only']}
    d=d[d.fold_id.between(-1,7)].copy()
    return d,lookup


def intervals(d):
    # One second each side supplies an extra raw publication at both window boundaries.
    start=[];end=[]
    for t in np.sort(d.signal_ns.to_numpy()):
        l=t-31*NS;r=t+NS
        if end and l<=end[-1]:end[-1]=max(end[-1],r)
        else:start.append(l);end.append(r)
    return np.array(start),np.array(end)


def run(member):
    d,lookup=select();items=json.loads((ROOT/'data/derived/full_mbo_v1/run_config.json').read_text())['members']
    target=(HERE/'windows');target.mkdir(exist_ok=True)
    item=items[member];receipt=HERE/f'extract_{member}.json'
    if receipt.exists():print('cached',member,flush=True);return
    ds={pd.Timestamp(day,tz='UTC').value//DAY:(day,h,lookup[day],intervals(h)) for day,h in d.groupby('utc_date') if lookup[day]['entry']['member_key']==item['key']}
    print('member',member,'eligible days',len(ds),'sigs',sum(len(v[1]) for v in ds.values()),flush=True)
    old=-1;state=None;parts=[];checks=[];orr=0;pubs=0;started=time.monotonic();lastord=-1
    def save(day_id):
        if not parts:return
        day,h,rec,_=ds[day_id];a=np.concatenate(parts)
        path=target/(day+'.npz')
        assert a[:,0].min()>=rec['entry']['first_ordinal'] and a[:,0].max()<=rec['entry']['last_ordinal']
        np.savez_compressed(path,source=a)
        checks.append(dict(date=day,signals=len(h),rows=len(a),bytes=path.stat().st_size,route=rec['entry']['selection']['route']))
    source=DbnSource(item['archive'],item['member'],block_records=262144)
    for block in source:
        ts=block['ts_recv'];dayid=ts//DAY
        for day_id in np.unique(dayid):
            key=int(day_id)
            if key not in ds:continue
            day,h,rec,(beg,end)=ds[key];route=rec['entry']['selection']['route']
            take=(dayid==day_id)&(block['publisher_id']==route[0])&(block['instrument_id']==route[1])&(block['channel_id']==route[2])
            ix=np.flatnonzero(take)
            if not len(ix):continue
            if key!=old:
                if old>=0:save(old)
                old=key;state=Dict.empty(types.uint64,VALUE);parts=[]
            b=block[ix];t=b['ts_recv'].astype(np.int64);idx=beg.searchsorted(t,'right')-1
            keep=(idx>=0)&(t<=end[np.maximum(0,idx)])
            action=np.ascontiguousarray(b['action'].view('uint8'));side=np.ascontiguousarray(b['side'].view('uint8'))
            ordinals=ix+orr
            life=track(state,b['order_id'],action,side,b['price'],b['size'],b['flags'],ordinals,keep)
            if keep.any():
                col=[ordinals[keep],t[keep],b['order_id'][keep].astype('int64'),action[keep],side[keep],
                    b['price'][keep],b['size'][keep],b['flags'][keep]]
                out=np.column_stack([*col,life]);parts.append(out)
        orr+=len(block)
    if old>=0:save(old)
    assert source.sha256==item['sha256'] and set(day for day,h,r,k in ds.values())=={x['date'] for x in checks}
    report=dict(member=item['member'],member_sha256=source.sha256,records_scanned=orr,compressed_bytes=item['compressed_bytes'],
        seconds=round(time.monotonic()-started,3),retained_records=sum(r['rows'] for r in checks),fields=FIELDS,days=checks)
    receipt.write_text(json.dumps(report,indent=2));print(member,report['seconds'],report['retained_records'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('members',type=int,nargs='*',default=[0,1,2])
    for m in parser.parse_args().members:run(m)
