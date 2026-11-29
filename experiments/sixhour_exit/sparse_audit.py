"""Independently replay raw-censored probes to the first full group beyond their expiry."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from spectrum.market import queue
from .passive import DEST,DAYS,LAT,sources,signals,member_job
from .pending import one as rebuild_pending


def rebuild(folder,lat,kind):
    old={p.stem:pd.read_parquet(p) for p in folder.glob('*.parquet')}
    dates=[d for d,g in old.items() if g.queue_status.isin([queue.CENSORED,queue.UNPLACED]).any()]
    tmp=DEST/'sparse_audit'/kind;tmp.mkdir(parents=True,exist_ok=True);src=sources();base=signals();groups={}
    for d in sorted(dates):
        row=src[d];groups.setdefault((row['archive'],row['member']),[]).append(row)
    for g in groups.values():member_job((g,base[base.day.isin([r['day'] for r in g])],lat,tmp))
    keys=['id','depth','ttl'];changes=[];changed_days=[]
    for d in sorted(dates):
        new=pd.read_parquet(tmp/(d+'.parquet'));orig=old[d];a=orig.set_index(keys);b=new.set_index(keys).reindex(a.index)
        same=(a.eq(b)|(a.isna()&b.isna())).all(axis=1);diff=~same
        for (_,i),(_,j) in zip(a[diff].iterrows(),b[diff].iterrows()):
            assert i.queue_status in (queue.CENSORED,queue.UNPLACED) and j.queue_status==queue.EXPIRED
            assert pd.isna(i.pnl) and j.pnl==0
            changes.append(dict(kind=kind,day=d,id=i.name[0],depth=i.name[1],ttl=i.name[2],old_status=i.status,new_status=j.status,
                old_queue=i.queue_status,new_queue=j.queue_status,old_end=i.end,new_end=j.end))
        if diff.any():
            changed_days.append(d);dst=folder/(d+'.parquet');temp=dst.with_suffix('.sparse_partial')
            new.to_parquet(temp,index=False);temp.replace(dst)
            if kind=='full':rebuild_pending(d)
    return dict(scanned=len(old),replayed=dates,changed=changed_days,rows=len(changes)),changes


def run():
    root=DEST/'sparse_audit';root.mkdir(exist_ok=True);receipts={};all_changes=[]
    saved=root/'verification.json'
    if saved.exists():
        previous=pd.read_csv(root/'changed_rows.csv')
        for (kind,day),rows in previous.groupby(['kind','day']):
            folder=DAYS if kind=='full' else DEST/'stress500'/'days'
            actual=pd.read_parquet(folder/(day+'.parquet'))
            got=rows.merge(actual[['id','depth','ttl','status','end']],on=['id','depth','ttl'],validate='one_to_one')
            assert len(got)==len(rows) and got.status.eq(got.new_status).all() and got.end.eq(got.new_end).all()
        print('Verified existing sparse capture correction,',len(previous),'rows');return
    for kind,folder,lat in [('full',DAYS,LAT),('stress500',DEST/'stress500'/'days',5*LAT)]:
        receipts[kind],changes=rebuild(folder,lat,kind);all_changes.extend(changes)
    pd.DataFrame(all_changes).to_csv(root/'changed_rows.csv',index=False)
    saved.write_text(json.dumps(receipts,indent=2))


if __name__=='__main__':run()
