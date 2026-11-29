"""Separate generic local excursion scale from POI semantics, signed flow and queue evidence."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .passive import DEST,DAYS
from .paths import BASE,OUT


def design():
    dates=json.loads((DEST/'protocol.json').read_text())['all_dates'];f=pd.concat([pd.read_parquet(DAYS/(d+'.parquet')) for d in dates],ignore_index=True)
    cutoff=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25)
    f=f[f.ttl.eq(15)&f.prob.ge(cutoff)&f.status.ne('unresolved')].copy();f['minutes']=(f.deadline-f.signal)/60e9
    scale=['f30_range','f120_range','post_spread']
    pace=[f'f{k}_{v}' for k in (30,120) for v in ('n_prints','travel','flips')]+['r30_100_count','r120_100_count']
    signed=[f'f{k}_{v}' for k in (30,120) for v in ('flow','eff','pressure','volume_per_brick100','spread_churn')]
    zone=['side','signal_room','minutes','kind','clock','prob'];place=['own_lots','opposite_lots','at_qty30','through_qty30','visits30','dwell30','beyond30']
    flow=pd.read_parquet(OUT.parent/'sixhour_flow/return.parquet',columns=['id','decision_ns','side',*scale[:-1],*pace,*signed])
    f=f.merge(flow,left_on=['id','signal','side'],right_on=['id','decision_ns','side'],validate='many_to_one',how='left')
    size=pd.read_parquet(DEST/'visible_best.parquet',columns=['id','own_lots','opposite_lots'])
    local=pd.read_parquet(DEST/'local_prints.parquet',columns=['id','depth','at_qty30','through_qty30'])
    visit=pd.read_parquet(DEST/'price_visits.parquet',columns=['id','depth','visits30','dwell30','beyond30'])
    f=f.merge(size,on='id',validate='many_to_one').merge(local,on=['id','depth'],validate='many_to_one').merge(visit,on=['id','depth'],validate='many_to_one')
    f.loc[f.visits30.isna(),['at_qty30','through_qty30']]=np.nan
    for c in pace+['own_lots','opposite_lots','at_qty30','through_qty30','visits30','f30_volume_per_brick100','f120_volume_per_brick100']:f[c]=np.log1p(f[c].clip(lower=0))
    f['hit']=f.status.eq('filled').astype(float)
    return f,dict(constant=[],geometry=zone+['post_spread'],scale=scale,pace=scale+pace,signed=scale+pace+signed,
                  zone=scale+pace+signed+zone,book=scale+pace+signed+zone+place)


def run():
    f,models=design();scores=[];deltas=[];rng=np.random.default_rng(312022);dest=DEST/'learning'
    for depth,z in f.groupby('depth'):
        z=z.reset_index(drop=True);train=z.split.eq('train');y=z.hit;pred=pd.DataFrame(index=z.index)
        for name,cols in models.items():
            if not cols:pred[name]=y[train].mean();continue
            x=pd.get_dummies(z[cols],dtype=float).replace([np.inf,-np.inf],np.nan);a=x[train]
            med=a.median().fillna(0.);iq=(a.quantile(.75)-a.quantile(.25)).replace(0.,1.).fillna(1.)
            arr=np.c_[((x.fillna(med)-med)/iq).clip(-6,6).to_numpy(),x.isna().to_numpy(float)]
            clf=LogisticRegression(C=.4,max_iter=300).fit(arr[train],y[train])
            pred[name]=clf.predict_proba(arr)[:,1]
        for split,h in z.groupby('split'):
            p=pred.loc[h.index];err=p.sub(h.hit,axis=0)**2;week=pd.to_datetime(h.day).dt.to_period('W-SUN')
            for name in models:
                scores.append(dict(split=split,depth=depth,model=name,n=len(h),n_filled=int(h.hit.sum()),brier=err[name].mean(),
                     auc=roc_auc_score(h.hit,p[name]) if h.hit.nunique()>1 else np.nan))
            for a,b in [('scale','constant'),('scale','geometry'),('pace','scale'),('signed','pace'),('zone','signed'),('book','zone'),('book','scale')]:
                diff=(err[a]-err[b]).groupby(week).agg(['sum','count']);n=len(diff);lo=hi=np.nan
                if n>=4:
                    begin=rng.integers(n,size=(4000,(n+1)//2));ix=((begin[:,:,None]+np.arange(2))%n).reshape(len(begin),-1)[:,:n]
                    values=diff['sum'].to_numpy()[ix].sum(axis=1)/diff['count'].to_numpy()[ix].sum(axis=1);lo,hi=np.quantile(values,[.025,.975])
                deltas.append(dict(split=split,depth=depth,model=a,reference=b,n=len(h),weeks=n,difference=(err[a]-err[b]).mean(),lo=lo,hi=hi))
    pd.DataFrame(scores).to_csv(dest/'physical_ablation.csv',index=False);pd.DataFrame(deltas).to_csv(dest/'physical_ablation_paired.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(1):run()
