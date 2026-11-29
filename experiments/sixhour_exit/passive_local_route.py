"""Exploratory conversion of exact-price flow and BBO visits into a deployable route choice."""
import argparse
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .passive import DEST,DAYS
from .passive_learn import build_forecasts,score


def run(reuse=False):
    days=json.loads((DEST/'protocol.json').read_text())['all_dates'];f=pd.concat([pd.read_parquet(DAYS/(d+'.parquet')) for d in days],ignore_index=True)
    f['method']=f.depth.astype(str)+'_'+f.ttl.astype(str);f['minutes_left']=(f.deadline-f.signal)/60e9
    dest=DEST/'local_route';dest.mkdir(exist_ok=True)
    if reuse:p=pd.read_parquet(dest/'forecasts.parquet')
    else:
        p=build_forecasts(f,variants=('local_mbo',));p.to_parquet(dest/'forecasts.parquet',index=False)
        score(f,p,dest)
    orig=pd.read_parquet(DEST/'learning'/'forecasts.parquet').query("variant=='flow_book'")
    keys=['id','method','cadence','split','day'];new=p[keys+['fill_probability','decomposed']].merge(orig[keys+['fill_probability','decomposed']],on=keys,suffixes=('','_old'),validate='one_to_one')
    y=f[['id','method','pnl','market','status']].copy();known=y.status.isin(['filled','cancelled','post_reject']);y['hit']=y.status.eq('filled').astype(float).where(known);y['increment']=y.pnl-y.market
    new=new.merge(y[['id','method','hit','increment']],on=['id','method'],validate='many_to_one');rows=[]
    for (cadence,split,method),z in new.groupby(['cadence','split','method']):
        a=z.fill_probability-z.hit;b=z.fill_probability_old-z.hit
        rows.append(dict(cadence=cadence,split=split,method=method,n=len(z),fill_known=int(a.count()),
            brier=(a*a).mean(),base_brier=(b*b).mean(),spread=(a*a-b*b).mean(),
            delta_rank=z.decomposed.corr(z.increment,method='spearman'),base_rank=z.decomposed_old.corr(z.increment,method='spearman')))
    pd.DataFrame(rows).to_csv(dest/'paired.csv',index=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--reuse',action='store_true')
    with threadpool_limits(1):run(ap.parse_args().reuse)
