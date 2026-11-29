"""Does a contingent market order or preserved FIFO priority pay after 15 unfilled seconds?"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from .pending import ROOT,QDIR
from .passive import DEST,DAYS
from .passive_scores import ledger_stats
from .paths import BASE
from .diagnostics import conf

C=['method_depth','side','prob','room','spread','away','minutes_left','kind','clock']
H=['prior_spread','move','eff','visited','log_ahead']


def forecasts(f):
    days=np.sort(pd.to_datetime(f.day.unique(),utc=True).asi8)
    f=f[f.eligible].copy().reset_index(drop=True);f['log_ahead']=np.log1p(f.level_ahead_at_placement.clip(lower=0));dt=pd.to_datetime(f.day,utc=True)
    day=pd.Series([v.value for v in dt]);week=day-dt.dt.weekday*86400*10**9;first=pd.Timestamp('2026-04-01',tz='UTC').value
    split=f.split.ne('train');out=[]
    for variant,cols in [('geometry',C),('after_wait',C+H)]:
        x=pd.get_dummies(f[cols],dtype=float).replace([np.inf,-np.inf],np.nan)
        for cadence in ('frozen','daily','weekly'):
            groups=pd.Series(first,index=f.index) if cadence=='frozen' else (day if cadence=='daily' else week)
            for cutoff in sorted(groups[split].unique()):
                hist=day.lt(cutoff);past=days[days<cutoff]
                if cadence!='frozen' and len(past)>60:hist &= day.ge(past[-60])
                apply=split&groups.eq(cutoff);p=f.loc[apply,['id','method_depth','decision_ns','day','split']].copy();p['cutoff']=cutoff;p['variant']=variant;p['cadence']=cadence
                for arm in ['keep','cross']:
                    delta=f[arm]-f.cancel;end=np.maximum(f[arm+'_end'],f.cancel_end);train=hist&end.ge(0)&end.lt(cutoff)&delta.notna()
                    p['latest_'+arm]=int(end[train].max()) if train.any() else -1;p['train_'+arm]=int(train.sum())
                    if train.sum()<100:p['ev_'+arm]=0.;continue
                    a=x.loc[train];med=a.median().fillna(0.);iq=(a.quantile(.75)-a.quantile(.25)).replace(0.,1.).fillna(1.)
                    def mat(mask):
                        z=x.loc[mask];return np.c_[((z.fillna(med)-med)/iq).clip(-6,6).to_numpy(),z.isna().to_numpy(float)]
                    reg=Ridge(alpha=45.).fit(mat(train),delta[train],sample_weight=np.full(int(train.sum()),1/3.));p['ev_'+arm]=reg.predict(mat(apply))
                assert (p[['latest_keep','latest_cross']].max(axis=1)<cutoff).all() and (cutoff<=p.decision_ns).all();out.append(p)
    return pd.concat(out,ignore_index=True)


def apply_action(z,choice):
    d=z.copy();d['action']=choice;d['pnl']=d.cancel;d['end']=d.cancel_end;d['status']=d.cancel_status
    for arm in ('cross','keep','market'):
        m=d.action.eq(arm);d.loc[m,'pnl']=d.loc[m,arm];d.loc[m,'end']=d.loc[m,arm+'_end'];d.loc[m,'status']='filled' if arm=='market' else d.loc[m,arm+'_status']
    return d


def evaluate(f,p):
    train=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob;out=[];wk=[];cohorts=[]
    for q in (.25,.75):
        for (split,depth),z in f[f.prob.ge(train.quantile(q))].groupby(['split','method_depth']):
            days=sorted(f.loc[f.split.eq(split),'day'].unique());m=z.eligible;plans=dict(cancel=apply_action(z,'cancel'),market=apply_action(z,'market'),
                keep=apply_action(z,np.where(m,'keep','cancel')),cross=apply_action(z,np.where(m,'cross','cancel')),
                conditional=apply_action(z,np.select([m&z.impulse,m&z.geometry_near],['cross','keep'],default='cancel')))
            if split!='train':
                for (variant,cadence),h in p[p.split.eq(split)&p.method_depth.eq(depth)].groupby(['variant','cadence']):
                    mes=z.merge(h[['id','ev_keep','ev_cross']],on='id',how='left',validate='one_to_one');a=mes[['ev_keep','ev_cross']].fillna(-np.inf).to_numpy()
                    selected=np.where(a.max(axis=1)>0.,np.where(a[:,0]>=a[:,1],'keep','cross'),'cancel')
                    plans[variant+'_'+cadence]=apply_action(mes,selected)
            base,led,_,base_week=ledger_stats(plans['cancel'],days);common=led[led.eligible]
            for name,g in [('all',common),('near',common[common.geometry_near]),('leaving',common[common.impulse])]:
                cohorts.append(dict(quantile=q,split=split,depth=depth,group=name,n=len(g),parent_orders=len(led),cancel_races=int(g.race.sum()),
                    known_keep=int((g.keep-g.cancel).notna().sum()),known_cross=int((g.cross-g.cancel).notna().sum()),
                    extra_fills_keep=int((g.keep_status.eq('filled')&~g.cancel_status.eq('filled')).sum()),extra_fills_cross=int((g.cross_status.eq('filled')&~g.cancel_status.eq('filled')).sum()),
                    keep_gain=(g.keep-g.cancel).sum(min_count=1),cross_gain=(g.cross-g.cancel).sum(min_count=1),
                    keep_mean=(g.keep-g.cancel).mean(),cross_mean=(g.cross-g.cancel).mean(),cross_median_room=g.room.median() if len(g) else np.nan))
            for name,zp in plans.items():
                st,orders,_,w=ledger_stats(zp,days);pair=pd.concat([w.net,base_week.net],axis=1,keys=['a','base']).dropna();pair=pair[w.days.reindex(pair.index)>=3];d=pair.a-pair.base;lo,hi=conf(d)
                out.append(dict(quantile=q,split=split,depth=depth,policy=name,**st,decisions=int(orders.eligible.sum()),
                    kept=int((orders.eligible&orders.action.eq('keep')).sum()),crossed=int((orders.eligible&orders.action.eq('cross')).sum()),
                    matched_weeks=len(d),increment_total=d.sum(min_count=1),increment_median=d.median(),lo=lo,hi=hi))
                wk.append(w.reset_index().assign(quantile=q,split=split,depth=depth,policy=name))
    pd.DataFrame(out).to_csv(ROOT/'accounts.csv',index=False);pd.DataFrame(cohorts).to_csv(ROOT/'cohorts.csv',index=False);pd.concat(wk).to_csv(ROOT/'weeks.csv',index=False)


def run():
    days=json.loads((DEST/'protocol.json').read_text())['all_dates'];f=pd.concat([pd.read_parquet(QDIR/(d+'.parquet')) for d in days],ignore_index=True)
    p=forecasts(f);p.to_parquet(ROOT/'forecasts.parquet',index=False);evaluate(f,p)
    long=pd.concat([pd.read_parquet(DAYS/(d+'.parquet'),columns=['id','depth','ttl','pnl','end','status']) for d in days]).query('ttl==60')
    pair=f.merge(long,left_on=['id','method_depth'],right_on=['id','depth'],validate='one_to_one');assert np.allclose(pair.keep,pair.pnl,equal_nan=True)
    uncertain=int(f.forward_uncertain.sum());(ROOT/'verification.json').write_text(json.dumps(dict(proposals=len(f),eligible=int(f.eligible.sum()),race=int(f.race.sum()),
          inaccessible_raw_queue_state=uncertain,keep_reproduced_all_original_60s_pnl=True,predictions=len(p),maturity_violations=0),indent=2))


if __name__=='__main__':
    with threadpool_limits(1):run()
