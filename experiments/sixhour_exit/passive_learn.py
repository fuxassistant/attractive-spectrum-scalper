"""Learn passive fill probability and the opportunity cost of an order that never fills."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .passive import DEST,DAYS
from .passive_scores import ledger_stats
from .passive_book import BOOK
from .paths import BASE,OUT

GEO=['side','kind','clock','prob','post_spread','signal_room','minutes_left','method','depth','ttl']
FLOW=[f'f{seconds}_{name}' for seconds in [30,120] for name in ['volume','n_prints','eff','range','travel','flow','spread_churn','spread_jump','volume_per_brick100']]+[f'r{seconds}_100_{name}' for seconds in [30,120] for name in ['count','net','turns']]


def features(f,variant):
    z=f[['id','signal',*GEO]].copy()
    cols=list(GEO)
    if variant in ('flow','flow_book','local_mbo'):
        source=pd.read_parquet(OUT.parent/'sixhour_flow/return.parquet',columns=['id','side','decision_ns',*FLOW]);z=z.merge(source,left_on=['id','side','signal'],right_on=['id','side','decision_ns'],how='left',validate='many_to_one')
        for c in FLOW:
            if c.endswith(('volume','n_prints','travel','volume_per_brick100','count','turns')):z[c]=np.log1p(z[c].clip(lower=0))
        z['depth_vs_range']=z.depth/(z.f30_range+.1);z['queue_flow']=z.depth*z.f30_flow
        cols+=FLOW+['depth_vs_range','queue_flow']
    if variant in ('book','flow_book','local_mbo'):
        top=pd.read_parquet(DEST/'visible_best.parquet',columns=['id','side','signal',*BOOK]);z=z.merge(top,on=['id','side','signal'],how='left',validate='many_to_one')
        for c in ['own_lots','opposite_lots','price_changes1','price_changes5','own_churn1','own_churn5']:z[c]=np.log1p(z[c])
        z['own_lots_if_on_best']=z.own_lots.where(z.depth.eq(0));cols+=BOOK+['own_lots_if_on_best']
    if variant=='local_mbo':
        print_cols=['at_qty30','through_qty30','opposing_qty30','since_at30']
        visit_cols=['visits30','dwell30','beyond30','last_prior_age30','last_prior_lots30']
        marks=pd.read_parquet(DEST/'local_prints.parquet',columns=['id','depth','available',*print_cols])
        places=pd.read_parquet(DEST/'price_visits.parquet',columns=['id','depth',*visit_cols]);n=len(z)
        z=z.merge(marks,on=['id','depth'],how='left',validate='many_to_one').merge(places,on=['id','depth'],how='left',validate='many_to_one')
        assert len(z)==n
        z.loc[~z.available.fillna(False)|z.visits30.isna(),print_cols]=np.nan
        for c in ['at_qty30','through_qty30','opposing_qty30','visits30','last_prior_lots30']:z[c]=np.log1p(z[c])
        for c in ['at_qty30','through_qty30','dwell30','beyond30']:
            name=c+'_by_depth';z[name]=z[c]*z.depth;cols.append(name)
        cols+=print_cols+visit_cols
    return pd.get_dummies(z[cols],dtype=float).replace([np.inf,-np.inf],np.nan)


def matrix(x,train,apply):
    a=x.loc[train];median=a.median().fillna(0.);iq=(a.quantile(.75)-a.quantile(.25)).replace(0.,1.).fillna(1.)
    def arr(sub):
        values=x.loc[sub];return np.c_[((values.fillna(median)-median)/iq).clip(-6,6).to_numpy(),values.isna().to_numpy(float)]
    return arr(train),arr(apply)


def fit(x,train,apply,y,which):
    # Each original signal can generate six counterfactual routes, reducing effective independent support.
    parent_only=which=='market_value'
    if train.sum()<(40 if parent_only else 240):return np.full(apply.sum(),.5 if which=='fill_probability' else 0.)
    a,b=matrix(x,train,apply);yy=y[train];weights=np.full(len(yy),1. if parent_only else 1/6.)
    if which=='fill_probability':
        if np.unique(yy).size==1:return np.full(len(b),yy.mean())
        clf=LogisticRegression(C=.5,max_iter=200,solver='lbfgs').fit(a,yy,sample_weight=weights)
        return clf.predict_proba(b)[:,1]
    # Retain tails in cash outcomes. Heavy tails are a cost of route selection.
    return Ridge(alpha=75.).fit(a,yy,sample_weight=weights).predict(b)


def build_forecasts(f,cadences=('frozen','daily','weekly'),variants=('geometry','flow','book','flow_book')):
    dt=pd.to_datetime(f.day,utc=True);day=pd.Series([t.value for t in dt]);week=day-dt.dt.weekday*86400*10**9
    first=pd.Timestamp('2026-04-01',tz='UTC').value;days=np.sort(day.unique());split=f.split.ne('train')
    known_fill=f.status.isin(['filled','cancelled','post_reject']);hit=f.status.eq('filled');path=f.pnl.notna()&f.market.notna()
    fill_terminal=f.fill.where(hit,f.end);value_terminal=np.maximum(f.end,f.market_end);delta=f.pnl-f.market
    records=[]
    for variant in variants:
        x=features(f,variant)
        for cadence in cadences:
            group=pd.Series(first,index=f.index) if cadence=='frozen' else (day if cadence=='daily' else week)
            for cutoff in sorted(group[split].unique()):
                train=day.lt(cutoff);earlier=days[days<cutoff]
                if cadence!='frozen' and len(earlier)>60:train &= day.ge(earlier[-60])
                apply=split&group.eq(cutoff);pred=f.loc[apply,['id','day','split','signal','depth','ttl','method','post_spread','prob']].copy()
                pred['variant']=variant;pred['cadence']=cadence;pred['cutoff']=cutoff
                for name,eligible,terminal,y in [('fill_probability',known_fill,fill_terminal,hit.astype(float)),('gain_if_filled',path&hit,value_terminal,delta),
                     ('missed_if_unfilled',path&~hit,value_terminal,f.market),('direct',path,value_terminal,delta)]:
                    tr=train&eligible&terminal.ge(0)&terminal.lt(cutoff)
                    pred['n_'+name]=int(tr.sum());pred['latest_'+name]=int(terminal[tr].max()) if tr.any() else -1
                    if tr.any():assert terminal[tr].max()<cutoff<=pred.signal.min()
                    pred[name]=fit(x,tr,apply,y,name)
                    if name=='fill_probability':
                        means=hit[tr].groupby(f.loc[tr,'method']).agg(['sum','count'])
                        pred['method_prior']=pred.method.map((means['sum']+1)/(means['count']+2)).fillna(.5)
                pred['decomposed']=pred.fill_probability*pred.gain_if_filled-(1-pred.fill_probability)*pred.missed_if_unfilled
                one=f.method.eq('0.0_15');market_train=train&one&f.market.notna()&f.market_end.ge(0)&f.market_end.lt(cutoff)
                market_apply=apply&one;value=fit(x,market_train,market_apply,f.market,'market_value')
                pred['market_value']=pred.id.map(pd.Series(value,index=f.loc[market_apply,'id']))
                pred['latest_market_value']=int(f.loc[market_train,'market_end'].max()) if market_train.any() else -1
                records.append(pred)
    return pd.concat(records,ignore_index=True)


def select(z,t,prediction,threshold,allow_wait=False):
    vals=t.pivot(index='id',columns='method',values=prediction);candidates=vals.idxmax(axis=1);value=vals.max(axis=1)
    meta=z.drop_duplicates('id').set_index('id');cut=0. if threshold=='zero' else .5*meta.post_spread
    passive_best=value.gt(cut+1e-8);wanted=candidates.where(passive_best,'market')
    if allow_wait:
        market=t.drop_duplicates('id').set_index('id').market_value
        wanted=wanted.where((market+value.where(passive_best,0.)).gt(cut+1e-8),'wait')
    joined=z.merge(wanted.rename('choice'),on='id',validate='many_to_one')
    passive=joined[joined.method.eq(joined.choice)].copy();orig=joined[joined.choice.eq('market')].drop_duplicates('id').copy()
    orig['pnl']=orig.market;orig['end']=orig.market_end;orig['status']='filled';orig['method']='market'
    return pd.concat([passive,orig],ignore_index=True)


def score(f,p,destination=None):
    dest=DEST/'learning' if destination is None else destination;dest.mkdir(exist_ok=True,parents=True)
    base=f[f.split=='train'].drop_duplicates('id').prob;scores=[];metrics=[];records=[];wk=[];waiting=[]
    for q in [.25,.75]:
        subset=f[f.prob.ge(base.quantile(q))];all_dates=f[['split','day']].drop_duplicates()
        for (variant,cadence,split),g in p[p.prob.ge(base.quantile(q))].groupby(['variant','cadence','split']):
            z=subset[subset.split.eq(split)];days=sorted(all_dates.loc[all_dates.split.eq(split),'day']);ids=z[['id','method','status','pnl','market']]
            obs=g.merge(ids,on=['id','method'],validate='one_to_one');obs['hit']=obs.status.eq('filled');known=obs[obs.status.ne('unresolved')];
            for method,t in [('all',known),*known.groupby('method')]:
                y=t.hit.to_numpy(float);fitted=t.fill_probability
                if not len(t):continue
                cash=t.pnl-t.market
                metrics.append(dict(quantile=q,variant=variant,cadence=cadence,split=split,method=method,n=len(t),rate=y.mean(),
                    brier=np.mean((y-fitted)**2),prior_brier=np.mean((y-t.method_prior)**2),auc=roc_auc_score(y,fitted) if len(np.unique(y))>1 else np.nan,
                    prior_auc=roc_auc_score(y,t.method_prior) if len(np.unique(y))>1 else np.nan,
                    rank_decomposed=cash.corr(t.decomposed,method='spearman'),rank_direct=cash.corr(t.direct,method='spearman')))
            for target in ['decomposed','direct']:
                for gate in ['zero','half_spread']:
                    for wait in (False,True):
                        tag=dict(quantile=q,variant=variant,cadence=cadence,split=split,target=target,gate=gate,allow_wait=wait);tab=select(z,g,target,gate,wait)
                        stat,led,d,w=ledger_stats(tab,days);scores.append(dict(**tag,**stat,passive_order=int(led.method.ne('market').sum()),
                            passive_fill=int((led.method.ne('market')&led.status.eq('filled')).sum())))
                        records.append(led[['id','day','method','status','pnl','market']].assign(**tag));wk.append(w.reset_index().assign(**tag))
                        if q==.25 and target=='decomposed' and gate=='zero':
                            for shadow in ('free_skip','reserve_skip'):
                                if shadow=='free_skip':s=tab[tab.method.eq('market')].copy()
                                else:
                                    s=tab.copy();skip=s.method.ne('market');s.loc[skip&s.pnl.notna(),'pnl']=0.;s.loc[skip,'status']='cancelled'
                                st,_,_,ww=ledger_stats(s,days);pair=pd.concat([w.net,ww.net],axis=1,keys=['r','skip']).dropna();pair=pair[w.days.reindex(pair.index)>=3]
                                waiting.append(dict(**tag,shadow=shadow,actual_median=stat['median_week'],skip_median=st['median_week'],
                                    paired_weeks=len(pair),net_difference=(pair.r-pair.skip).sum(),median_difference=(pair.r-pair.skip).median(),
                                    actual_fills=stat['fills'],shadow_fills=st['fills']))
    pd.DataFrame(scores).to_csv(dest/'accounts.csv',index=False);pd.DataFrame(metrics).to_csv(dest/'metrics.csv',index=False)
    pd.concat(records).to_parquet(dest/'orders.parquet',index=False);pd.concat(wk).to_csv(dest/'weeks.csv',index=False)
    pd.DataFrame(waiting).to_csv(dest/'route_or_skip.csv',index=False)


def run():
    d=json.loads((DEST/'protocol.json').read_text());f=pd.concat([pd.read_parquet(DAYS/(s+'.parquet')) for s in d['all_dates']],ignore_index=True)
    f['method']=f.depth.astype(str)+'_'+f.ttl.astype(str);f['minutes_left']=(f.deadline-f.signal)/60e9
    dest=DEST/'learning';dest.mkdir(exist_ok=True);p=build_forecasts(f);p.to_parquet(dest/'forecasts.parquet',index=False);score(f,p)


if __name__=='__main__':
    with threadpool_limits(1):run()
