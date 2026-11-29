"""Pair fill-probability forecasts on the same signal/action and resample entire weeks."""
import json
import numpy as np
import pandas as pd
from .passive import DEST,DAYS
from .paths import BASE


def run():
    folder=DEST/'learning';p=pd.read_parquet(folder/'forecasts.parquet');cut=pd.read_parquet(BASE/'predictions.parquet').query("split=='train' and model=='geometry'").prob.quantile(.25)
    dates=json.loads((DEST/'protocol.json').read_text())['all_dates'];data=pd.concat([pd.read_parquet(DAYS/(d+'.parquet'),columns=['id','depth','ttl','status']) for d in dates],ignore_index=True)
    data['method']=data.depth.astype(str)+'_'+data.ttl.astype(str);data=data[data.status.ne('unresolved')].copy();data['filled']=data.status.eq('filled').astype(float)
    a=p[p.prob.ge(cut)].merge(data[['id','method','filled']],on=['id','method'],validate='many_to_one');a['sq']=(a.fill_probability-a.filled)**2;a['prior_sq']=(a.method_prior-a.filled)**2
    keys=['id','day','method','split','cadence'];wide=a.pivot(index=keys,columns='variant',values='sq').reset_index();wide=wide.merge(a.drop_duplicates(keys)[keys+['prior_sq']],on=keys,validate='one_to_one')
    out=[];rng=np.random.default_rng(20261130)
    for (split,cadence),f in wide.groupby(['split','cadence']):
        for method,z in [('all',f),*f.groupby('method')]:
            for variant,ref in [('geometry','prior_sq'),('flow','geometry'),('book','geometry'),('flow_book','geometry'),('flow_book','prior_sq')]:
                diff=z[variant]-z[ref];weeks=pd.to_datetime(z.day).dt.to_period('W-SUN');s=diff.groupby(weeks).agg(['sum','count']);n=len(s)
                if n>=4:
                    starts=rng.integers(n,size=(3000,(n+1)//2));j=((starts[:,:,None]+np.arange(2))%n).reshape(len(starts),-1)[:,:n]
                    means=s['sum'].to_numpy()[j].sum(axis=1)/s['count'].to_numpy()[j].sum(axis=1);lo,hi=np.quantile(means,[.025,.975])
                else:lo=hi=np.nan
                out.append(dict(split=split,cadence=cadence,method=method,variant=variant,reference=ref,n=len(z),weeks=n,brier=z[variant].mean(),
                           reference_brier=z[ref].mean(),difference=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(out).to_csv(folder/'paired_fill_error.csv',index=False)


if __name__=='__main__':run()
