"""Was there an actual exchange print at/through the offered price before FIFO expiry?"""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from spectrum.market import queue
from .passive import DEST,DAYS,sources
from .paths import BASE

ROOT=DEST/'print_reach'


def one(day,raw):
    folder=ROOT/'days';folder.mkdir(parents=True,exist_ok=True);path=folder/(day+'.parquet')
    if path.exists():return
    f=pd.read_parquet(DAYS/(day+'.parquet'));ends=np.flatnonzero(raw['flags']&128);ix=np.flatnonzero(raw['action']==ord('T'))
    group=np.searchsorted(ends,ix);times=raw['ts'][ends[group]];prices=raw['price'][ix];aggressor=raw['side'][ix];size=raw['size'][ix]
    assert np.all(np.diff(times)>=0);rows=[]
    for r in f.itertuples():
        rest=r.queue_status in [queue.FILLED,queue.EXPIRED,queue.CENSORED]
        finish=r.fill if r.fill>=0 else r.cancel_effective;a=times.searchsorted(r.queue_place,'left');b=times.searchsorted(finish,'right')
        v=(prices[a:b]-round(r.limit*10**9))*r.side
        good=v<=0;opposite=aggressor[a:b]==(ord('A') if r.side>0 else ord('B'));signed=good&opposite
        if not rest:good[:]=False;signed[:]=False
        broad=bool(good.any());first=int(times[a+np.flatnonzero(good)[0]]) if broad else -1
        isfilled=r.status=='filled'
        if isfilled:assert r.queue_place<=first<=r.fill
        rows.append(dict(id=r.id,day=day,split=r.split,prob=r.prob,depth=r.depth,ttl=r.ttl,rested=rest,filled=isfilled,proof=r.proof,
              printed=broad,signed_printed=bool(signed.any()),through=bool(rest and np.any(v<0)),first_print=first,
              same_or_through_qty=int(size[a:b][good].sum()),opposing_qty=int(size[a:b][signed].sum())))
    z=pd.DataFrame(rows);temp=path.with_suffix('.partial');z.to_parquet(temp,index=False);temp.replace(path)


def run(with_depth_check=False):
    (ROOT/'days').mkdir(parents=True,exist_ok=True);dates=[d for d in json.loads((DEST/'protocol.json').read_text())['all_dates'] if d>='2026-06-01']
    from .legacy_depth import DAYS as schedule_days
    from .legacy_pending_depth import DEST as depth_check,one as check_depth
    if with_depth_check:(depth_check/'days').mkdir(parents=True,exist_ok=True)
    def needs_depth(d):return with_depth_check and (schedule_days/(d+'.parquet')).exists() and not (depth_check/'days'/(d+'.parquet')).exists()
    src=sources();groups={}
    for d in dates:
        if (ROOT/'days'/(d+'.parquet')).exists() and not needs_depth(d):continue
        r=src[d];groups.setdefault((r['archive'],r['member']),[]).append(r)
    for (archive,member),items in groups.items():
        key={r['key']:r['day'] for r in items};req=[{k:r[k] for k in ['key','route','first_ordinal','last_ordinal','records']} for r in items]
        for name,raw in queue.capture_tapes(archive,member,req,block_records=262144):
            d=key[name];one(d,raw)
            if needs_depth(d):check_depth(d,raw)
            print(d,flush=True)
    p=pd.read_parquet(DEST/'learning/forecasts.parquet').query("cadence=='frozen' and variant=='flow_book'")[['id','method','fill_probability']]
    cut=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25)
    f=pd.concat([pd.read_parquet(ROOT/'days'/(d+'.parquet')) for d in dates],ignore_index=True);f['method']=f.depth.astype(str)+'_'+f.ttl.astype(str)
    f=f[f.prob.ge(cut)].merge(p,on=['id','method'],validate='one_to_one');rows=[]
    def auc(y,score):return roc_auc_score(y,score) if y.nunique()>1 else np.nan
    for (split,depth,ttl),z in f.groupby(['split','depth','ttl']):
        work=z[z.rested];seen=work[work.printed];signed=work[work.signed_printed]
        rows.append(dict(split=split,depth=depth,ttl=ttl,offered=len(z),rested=len(work),prints=len(seen),signed_prints=len(signed),fills=int(z.filled.sum()),
            never_printed=int((~work.printed).sum()),printed_not_filled=int((~seen.filled).sum()),filled_without_print=int((z.filled&~z.printed).sum()),
            fill_if_print=seen.filled.mean(),fill_if_signed_print=signed.filled.mean(),fraction_strictly_through=work.through.mean(),
            auc_total_fill=auc(z.filled,z.fill_probability),auc_price_print=auc(z.printed,z.fill_probability),
            auc_fifo_given_print=auc(seen.filled,seen.fill_probability)))
    pd.DataFrame(rows).to_csv(ROOT/'decomposition.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--with-depth-check',action='store_true');run(p.parse_args().with_depth_check)
