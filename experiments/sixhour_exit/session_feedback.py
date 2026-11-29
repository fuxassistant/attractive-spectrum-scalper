"""Characterize which still-available offers change after matured wins or losses earlier today."""
import numpy as np
import pandas as pd
from .session_route import ROOT,ACTIONS,prepare
from .scores import account


def choice(g,wait):
    a=g[ACTIONS[1:]].to_numpy();best=a.argmax(axis=1);gain=a[np.arange(len(g)),best]
    result=np.where(gain>1e-8,np.asarray(ACTIONS[1:])[best],'market')
    if wait:result=np.where(g.market.to_numpy()+np.maximum(gain,0.)>1e-8,result,'wait')
    return result


def run():
    _,f,u,y,end=prepare();ns=u.signal.to_numpy();ds=u.day.to_numpy()
    past=[]
    for i in range(len(u)):
        valid=(ds==ds[i])&(ns<ns[i])&(end[:,0]>=0)&(end[:,0]<ns[i])
        past.append(dict(id=u.id.iat[i],prior=int(valid.sum()),cash_before=y[valid,0].sum(),
                         known_before_ns=int(end[valid,0].max()) if valid.any() else -1))
    prior=pd.DataFrame(past);p=pd.read_parquet(ROOT/'forecasts.parquet').query("cadence=='weekly' and memory=='full'")
    a=p[~p.matured_today].set_index('id');b=p[p.matured_today].set_index('id').reindex(a.index);assert np.array_equal(a.signal,b.signal)
    offered=f[['id','day','signal','method','pnl','end','status']].copy()
    missed=offered[offered.method.eq('market')].assign(method='wait',pnl=0.,end=lambda x:x.signal,status='cancelled')
    offered=pd.concat([offered,missed],ignore_index=True);summary=[];changes=[]
    for wait in (False,True):
        d=a[['day','signal','split','regime']].reset_index().merge(prior,on='id',validate='one_to_one')
        d['old']=choice(a,wait);d['new']=choice(b,wait)
        assert (d.known_before_ns<d.signal).all() and np.array_equal(d.prior,b.observed_today)
        d['regime_today']=np.select([d.prior.eq(0),d.cash_before.lt(-1e-8),d.cash_before.gt(1e-8)],['no_closed','losing','winning'],default='flat')
        for route in ['old','new']:
            h=offered.rename(columns={'method':route,'pnl':route+'_pnl','end':route+'_end','status':route+'_status'})
            d=d.merge(h[['id',route,route+'_pnl',route+'_end',route+'_status']],on=['id',route],validate='one_to_one')
        for split,z in d.groupby('split'):
            base=account(z[z.old.ne('wait')].assign(pnl=lambda h:h.old_pnl,end=lambda h:h.old_end));ids=set(base.id)
            for cohort,g in [('all_offers',z),('old_active_ledger',z[z.id.isin(ids)])]:
                for group,v in g.groupby('regime_today'):
                    delta=v.new_pnl-v.old_pnl;changed=v.old.ne(v.new)
                    summary.append(dict(split=split,allow_wait=wait,cohort=cohort,group=group,n=len(v),known=int(delta.count()),
                        prior_median=v.prior.median(),prior_cash_median=v.cash_before.median(),changed=int(changed.sum()),
                        changed_to_market=int((changed&v.new.eq('market')).sum()),changed_to_wait=int((changed&v.new.eq('wait')).sum()),
                        changed_to_deep=int((changed&v.new.str.startswith(('0.5_','1.0_'))).sum()),
                        baseline_cash=v.loc[delta.notna(),'old_pnl'].sum(),new_cash=v.loc[delta.notna(),'new_pnl'].sum(),increment=delta.sum()))
            changes.append(z.assign(allow_wait=wait))
    pd.DataFrame(summary).to_csv(ROOT/'matured_groups.csv',index=False)
    pd.concat(changes,ignore_index=True).to_parquet(ROOT/'matured_choices.parquet',index=False)


if __name__=='__main__':run()
