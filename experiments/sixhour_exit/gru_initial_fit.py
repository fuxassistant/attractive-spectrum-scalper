"""At an existing GC fill, predict reaching +2g and the value of early invalidation."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score,brier_score_loss
from threadpoolctl import threadpool_limits
from .gru_initial import ROOT,BASE
from .gru_management import read_births
from .gru_management_scores import sum_complete,weekly
from .gru_stop_runtime import runtime_day,CLOCK,TREND,BRICKS,LEVEL
from .passive import DEST


def features(f):
    dest=ROOT/'entry_features.parquet'
    if dest.exists():return pd.read_parquet(dest)
    days=json.loads((DEST/'protocol.json').read_text())['all_dates'];births=read_births(days)
    s=f[f.scale.notna()].copy();s['now']=s.entry;s['mark_g']=-s.spread/s.scale;s['log_spread']=np.log(s.spread)
    with ThreadPoolExecutor(2) as pool:
        rows=[r for chunk in pool.map(lambda p:runtime_day(p,births),s.groupby('day')) for r in chunk]
    x=pd.DataFrame(rows);assert x.entry.is_unique
    for case in s.sample(4,random_state=2906).itertuples():
        check=runtime_day((case.day,s[s.entry.eq(case.entry)]),births,trunc_ns=case.entry)[0]
        original=x[x.entry.eq(case.entry)].iloc[0]
        for k in check:assert np.isclose(check[k],original[k],atol=1e-8,equal_nan=True),(case.entry,k)
    x.to_parquet(dest,index=False);return x


def forecast(f,cal):
    stamps=pd.to_datetime(f.day,utc=True);day=stamps.astype('int64').to_numpy();week=day-stamps.dt.weekday.to_numpy()*86400*10**9
    april=pd.Timestamp('2026-04-01',tz='UTC').value;history=pd.to_datetime(cal,utc=True).asi8;out=[]
    cash=f[['g2','real5']].sub(f.parent,axis=0).div(f.scale,axis=0).to_numpy()
    reached=f.vol_active.ge(0).to_numpy();observed=f.scale.notna()&(f.vol_active.ge(0)|f.vol_reason.ge(0))
    mature=f.parent_exit.to_numpy();reach_observed=observed.to_numpy()
    f=f.assign(log_g=np.log(f.scale),log_spread=np.log(f.spread),atr_g=f.atr_prior20/f.scale,phase2=f.phase.eq(2),phase3=f.phase.eq(3))
    basic=['side','phase2','phase3','log_g','log_spread','atr_g']
    views={'entry':basic,'market':basic+CLOCK+TREND+BRICKS+['real_'+k for k in LEVEL]}
    for view,names in views.items():
        x=f[names].to_numpy(float)
        for name,split in [('frozen',np.full(len(f),april)),('daily',day),('weekly',week)]:
            for cutoff in np.unique(split):
                app=split==cutoff
                if name=='frozen':app &= day>=april
                use=(day<cutoff)&(mature>0)&(mature<cutoff)&np.isfinite(cash).all(axis=1)&reach_observed
                old=history[history<cutoff]
                if name!='frozen' and len(old)>90:use &= day>=old[-90]
                z=f.loc[app,['entry','day']].copy();z['view']=view;z['cadence']=name;z['cutoff']=cutoff;z['n_train']=use.sum()
                z['latest']=mature[use].max() if use.any() else -1
                prior=reached[use].mean() if use.sum()>=10 else .5
                z['prior']=prior;z['p_reach']=prior;z['v_g2']=0.;z['v_real5']=0.
                if use.sum()>=80 and reached[use].min()!=reached[use].max():
                    tr=x[use];med=np.nan_to_num(np.nanmedian(tr,axis=0));q=np.nanquantile(tr,[.25,.75],axis=0);iqr=np.nan_to_num(q[1]-q[0],nan=1.);iqr[iqr<1e-10]=1.
                    def scaled(values):
                        missing=~np.isfinite(values)
                        return np.column_stack([np.clip((np.where(missing,med,values)-med)/iqr,-5,5),missing.astype(float)])
                    train=scaled(tr);test=scaled(x[app])
                    z['p_reach']=LogisticRegression(C=.15,max_iter=450).fit(train,reached[use]).predict_proba(test)[:,1]
                    z[['v_g2','v_real5']]=Ridge(alpha=30.).fit(train,cash[use]).predict(test)
                assert (z.latest<cutoff).all() and (z.entry>=cutoff).all();out.append(z)
    return pd.concat(out,ignore_index=True),reach_observed


def report(f,p,cal,known_reach):
    market=f.set_index('entry');cash=market[['day','parent','g2','real5']].copy()
    stats=[];prediction=[]
    for (view,cadence),z in p.groupby(['view','cadence']):
        o=z.set_index('entry');choice=np.column_stack([np.zeros(len(o)),o.v_g2,o.v_real5]).argmax(axis=1)
        z=z.copy();z['action']=choice;o=z.set_index('entry').reindex(cash.index)
        key=view+'_'+cadence;cash[key]=np.select([o.action.eq(1),o.action.eq(2)],[cash.g2,cash.real5],default=cash.parent)
        for tag,lower,upper in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999')]:
            ok=(known_reach & market.scale.notna().to_numpy() & market.day.between(lower,upper).to_numpy() & o.n_train.ge(80).to_numpy())
            yy=market.vol_active.ge(0).to_numpy()[ok];ev=o.p_reach.to_numpy()[ok]
            if len(yy)<2 or yy.min()==yy.max():continue
            prediction.append(dict(view=view,cadence=cadence,period=tag,states=len(yy),reach=yy.mean(),auc=roc_auc_score(yy,ev),
                brier=brier_score_loss(yy,ev),prior_brier=brier_score_loss(yy,o.prior.to_numpy()[ok]),low=yy[ev<=np.quantile(ev,.25)].mean(),
                high=yy[ev>=np.quantile(ev,.75)].mean(),selected_g2=o.action.to_numpy()[ok].tolist().count(1),selected_real5=o.action.to_numpy()[ok].tolist().count(2)))
    daily=cash.groupby('day').agg(sum_complete).reindex(cal.index);daily.loc[~daily.index.isin(cash.day)]=0.;daily=daily.where(cal.parent_known,np.nan)
    for tag,lo,hi in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999')]:
        d=daily[(daily.index>=lo)&(daily.index<=hi)];known=d.dropna();w=weekly(d).dropna()
        for arm in d:stats.append(dict(period=tag,arm=arm,days=len(known),weeks=len(w),cash=known[arm].sum(),median_week=w[arm].median(),delta_parent=(known[arm]-known.parent).sum(),
             paired_week=(w[arm]-w.parent).median(),positive_weeks=w[arm].gt(1e-8).sum()))
    pd.DataFrame(stats).to_csv(ROOT/'learning_accounts.csv',index=False);pd.DataFrame(prediction).to_csv(ROOT/'learning_prediction.csv',index=False)


def run():
    ROOT.mkdir(exist_ok=True);f=pd.read_parquet(BASE/'paths.parquet').sort_values('entry').reset_index(drop=True);x=features(f)
    barriers=pd.read_parquet(ROOT/'paths.parquet',columns=['entry','g2','real5'])
    data=f.merge(x,on='entry',how='left',validate='one_to_one').merge(barriers,on='entry',validate='one_to_one')
    cal=pd.read_csv(BASE/'calendar.csv').set_index('day');p,known=forecast(data,cal.index);p.to_parquet(ROOT/'entry_forecasts.parquet',index=False);report(data,p,cal,known)
    (ROOT/'learning_audit.json').write_text(json.dumps(dict(entries=len(data),market_features=len(x),native_truncations=4,rows=len(p),closed_before_training=bool((p.latest<p.cutoff).all())),indent=2))


if __name__=='__main__':
    with threadpool_limits(1):run()
