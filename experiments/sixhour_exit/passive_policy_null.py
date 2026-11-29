"""Shuffle eligible route assignments, then run the single-slot book again."""
import argparse
import json
import numpy as np
import pandas as pd
from numba import njit
from .passive import DEST,DAYS
from .paths import BASE


@njit(nogil=True)
def byweek(dt,wk,signal,ends,cash,action,week_count):
    out=np.zeros(week_count);known=np.ones(week_count,np.bool_);prev=-1;free=-1
    for i in range(len(dt)):
        if dt[i]!=prev:free=-1;prev=dt[i]
        if signal[i]<free:continue
        method=action[i]
        if method<0:continue
        v=cash[i,method]
        if not np.isfinite(v):known[wk[i]]=False;free=np.iinfo(np.int64).max;continue
        free=ends[i,method];out[wk[i]]+=v
    return np.where(known,out,np.nan)


def run(local=False):
    dest=DEST/('local_route' if local else 'learning');meta=json.loads((DEST/'protocol.json').read_text());rows=pd.concat([pd.read_parquet(DAYS/(d+'.parquet')) for d in meta['all_dates']],ignore_index=True)
    rows['method']=rows.depth.astype(str)+'_'+rows.ttl.astype(str);pred=pd.read_parquet(dest/'forecasts.parquet')
    train=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob
    res=[]
    for q in (.25,.75):
        cut=train.quantile(q);rr=rows[rows.prob.ge(cut)];pp=pred[pred.prob.ge(cut)]
        for split in ('cal','test','sept'):
            g=rr[rr.split.eq(split)];all_dates=sorted(rows.loc[rows.split.eq(split),'day'].unique())
            weeks=pd.Series(pd.to_datetime(all_dates)).dt.to_period('W-SUN').astype(str);labels=sorted(weeks.unique());keep=weeks.value_counts().reindex(labels).ge(3).to_numpy()
            z=g.drop_duplicates('id').sort_values(['day','signal','id']).set_index('id');ids=z.index
            dates=pd.Categorical(z.day,categories=all_dates).codes.astype('int64');wi=pd.Categorical(pd.to_datetime(z.day).dt.to_period('W-SUN').astype(str),categories=labels).codes.astype('int64')
            width=z.post_spread.gt(.4).to_numpy();far=z.signal_room.abs().gt(2.).to_numpy();strata=pd.DataFrame(dict(w=wi,s=z.side.to_numpy(),wide=width,far=far))
            strata=[p.index.to_numpy() for _,p in strata.groupby(['w','s','wide','far'])];signal=z.signal.to_numpy()
            cols=sorted(g.method.unique());cash=np.c_[z.market,g.pivot(index='id',columns='method',values='pnl').reindex(index=ids,columns=cols).to_numpy()]
            ends=np.c_[z.market_end,g.pivot(index='id',columns='method',values='end').reindex(index=ids,columns=cols).to_numpy()].astype(np.int64)
            for (variant,cadence),t in pp[pp.split.eq(split)].groupby(['variant','cadence']):
                for target in ('decomposed','direct'):
                    vals=t.pivot(index='id',columns='method',values=target).reindex(index=ids,columns=cols).to_numpy();best=vals.argmax(axis=1)+1
                    for gate in ('zero','half_spread'):
                        th=0 if gate=='zero' else .5*z.post_spread.to_numpy();action=np.where(vals.max(axis=1)>th+1e-8,best,0).astype(np.int64)
                        check_wait=target=='decomposed' and gate=='zero' and variant in ('geometry','flow_book','local_mbo') and cadence in ('weekly','daily')
                        for wait in ((False,True) if check_wait else (False,)):
                            chosen=action.copy()
                            if wait:
                                mark=t.drop_duplicates('id').set_index('id').market_value.reindex(ids).to_numpy()
                                chosen=np.where(mark+np.where(chosen>0,vals.max(axis=1),0.)>th+1e-8,chosen,-1)
                            rng=np.random.default_rng(20261130);batches=[]
                            for step in range(400):
                                act=chosen.copy()
                                if step:
                                    for ix in strata:act[ix]=rng.permutation(act[ix])
                                batches.append(byweek(dates,wi,signal,ends,cash,act,len(labels)))
                            tab=np.asarray(batches);common=keep&np.isfinite(tab).all(axis=0)
                            if not common.any():continue
                            weekly=tab[:,common];summary=[('sum',weekly.sum(axis=1)),('median',np.median(weekly,axis=1))]
                            for metric,xx in summary:
                                null=xx[1:];res.append(dict(quantile=q,split=split,variant=variant,cadence=cadence,target=target,gate=gate,allow_wait=wait,metric=metric,
                                    common_weeks=int(common.sum()),n=len(chosen),passive=int((chosen>0).sum()),wait=int((chosen<0).sum()),actual=xx[0],null_median=np.median(null),
                                    lo=np.quantile(null,.025),hi=np.quantile(null,.975),upper_tail=(1+(null>=xx[0]-1e-8).sum())/len(xx)))
    pd.DataFrame(res).to_csv(dest/'permuted_routes.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--local',action='store_true');run(p.parse_args().local)
