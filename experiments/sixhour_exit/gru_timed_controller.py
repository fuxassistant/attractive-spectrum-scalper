"""Match the response horizon of stop-state signals to seven executable counterfactual actions."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .gru_stop_state import ROOT,PRIMARY,BASE,BASIC,CONTEXT,TAPE
from .gru_management_scores import weekly,sum_complete
from .diagnostics import conf

OPTIONS=['sec3','sec30','sec180','sec900','half_g','one_g','hold']


def fit(xy,calendar):
    f=xy;day=pd.to_datetime(f.day,utc=True).astype('int64');monday=day-pd.to_datetime(f.day,utc=True).dt.weekday*86400*10**9;dates=pd.to_datetime(calendar,utc=True).asi8
    april=pd.Timestamp('2026-04-01',tz='UTC').value;pay=f[OPTIONS].sub(f.close,axis=0).div(f.scale,axis=0);complete=pay.notna().all(axis=1);records=[]
    for view,features in [('protection',BASIC),('full',BASIC+CONTEXT+TAPE)]:
        x=f[features].copy();phase=x.pop('phase');x['phase2']=phase.eq(2).astype(float);x['phase3']=phase.eq(3).astype(float)
        for cadence,group in [('frozen',np.full(len(f),april)),('daily',day.to_numpy()),('weekly',monday.to_numpy())]:
            for cutoff in np.unique(group):
                apply=group==cutoff
                if cadence=='frozen':apply &= day.ge(cutoff).to_numpy()
                train=day.lt(cutoff)&f.latest.lt(cutoff)&complete;before=dates[dates<cutoff]
                if cadence!='frozen' and len(before)>90:train &= day.ge(before[-90])
                z=f.loc[apply,['entry','now','day']].copy();z['view']=view;z['cadence']=cadence;z['cutoff']=cutoff;z['n']=int(train.sum())
                z['last_mature']=f.latest[train].max() if train.any() else -1
                z[OPTIONS]=0.
                if train.sum()>=80:
                    subset=x[train];med=subset.median().fillna(0.);iq=(subset.quantile(.75)-subset.quantile(.25)).replace(0.,1.).fillna(1.)
                    def array(t):return np.column_stack([((t.fillna(med)-med)/iq).clip(-5,5).to_numpy(),t.isna().to_numpy(float)])
                    q=Ridge(alpha=30.).fit(array(subset),pay[train].to_numpy()).predict(array(x[apply]));z.loc[:,OPTIONS]=q
                assert (z.last_mature<z.cutoff).all() and (z.cutoff<=z.now).all();records.append(z)
    return pd.concat(records,ignore_index=True)


def run():
    dest=ROOT/'timed';dest.mkdir(exist_ok=True);f=pd.read_parquet(ROOT/'states.parquet');out=pd.read_parquet(PRIMARY/'wait_paths.parquet');cal=pd.read_csv(BASE/'calendar.csv').set_index('day');calendar=sorted(cal.index)
    extra=[c for c in out if c not in f or c=='entry'];z=f.merge(out[extra],on='entry',validate='one_to_one');endings=['close_end','hold_end',*[opt+'_end' for opt in OPTIONS if opt!='hold']]
    z['latest']=z[endings].max(axis=1);p=fit(z,calendar);p.to_parquet(dest/'predictions.parquet',index=False)
    src=pd.read_parquet(BASE/'paths.parquet').set_index('entry');z=z.set_index('entry').sort_index();cash=pd.DataFrame({'day':src.day,'parent':src.parent});predict=[];chosen=[]
    def install(name,pnl):
        v=src.vol.copy();v.loc[z.index]=pnl;cash[name]=v
    for arm in ['close',*OPTIONS]:install(arm,z[arm])
    # Upper envelope counts only opportunities where all compared alternatives are observed.
    factual=z[['close',*OPTIONS]];oracle=factual.max(axis=1).where(factual.notna().all(axis=1));install('future_oracle',oracle)
    for (view,cadence),g in p.groupby(['view','cadence']):
        pr=g.set_index('entry').reindex(z.index);pred=pr[OPTIONS];qualified=pr.n.ge(80);choice=pred.fillna(-np.inf).idxmax(axis=1).where(pred.max(axis=1)>1e-8,'close');choice=choice.where(qualified,'hold')
        columns=['close',*OPTIONS];array=factual.to_numpy();codes=pd.Index(columns).get_indexer(choice);assert (codes>=0).all()
        multi=pd.Series(array[np.arange(len(z)),codes],index=z.index);install(view+'_'+cadence+'_multi',multi)
        chosen.append(pd.DataFrame({'entry':z.index,'day':z.day.to_numpy(),'choice':choice.to_numpy(),'view':view,'cadence':cadence}))
        for action in OPTIONS:
            use=pr[action].gt(1e-8)&qualified;pnl=z[action].where(use,z.close);install(view+'_'+cadence+'_'+action,pnl)
            for period,sel in [('all',np.ones(len(z),bool)),('apr_may',z.day.between('2026-04-01','2026-05-31')),('late',z.day.ge('2026-06-01'))]:
                mask=sel&qualified&z[action].notna()&z.close.notna();real=z.loc[mask,action]-z.loc[mask,'close'];score=pr.loc[mask,action];yes=real.gt(1e-8)
                if not len(real):continue
                predict.append(dict(period=period,view=view,cadence=cadence,action=action,n=len(real),rank=score.corr(real,method='spearman'),
                   auc=roc_auc_score(yes,score) if yes.nunique()>1 else np.nan,mean=real.mean(),positive=real.gt(1e-8).sum(),negative=real.lt(-1e-8).sum(),
                   selected=use[mask].sum(),selected_increment=real[use[mask]].sum(),never_filtered_increment=real.sum()))
    d=cash.groupby('day').agg(sum_complete).reindex(calendar);d.loc[~d.index.isin(src.day)]=0.;d=d.where(cal.parent_known,np.nan);d.to_csv(dest/'daily.csv');rows=[]
    for label,lo,hi in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999'),('sep_after','2026-09-02','9999')]:
        pr=d[(d.index>=lo)&(d.index<=hi)];w=weekly(pr);common=w.dropna();known=pr.dropna()
        for arm in d:
            dv=w[arm]-w.close;lb,ub=conf(dv.dropna());rows.append(dict(period=label,arm=arm,days=len(known),weeks=len(common),cash=known[arm].sum(),median_week=common[arm].median(),
                    median_day=known[arm].median(),positive_weeks=common[arm].gt(1e-8).sum(),positive_days=known[arm].gt(1e-8).sum(),cash_vs_close=(known[arm]-known.close).sum(),
                    cash_vs_hold=(known[arm]-known.hold).sum(),paired_med_vs_close=dv.median(),paired_ci_lo=lb,paired_ci_hi=ub))
    pd.DataFrame(rows).to_csv(dest/'accounts.csv',index=False);pd.DataFrame(predict).to_csv(dest/'predictability.csv',index=False);pd.concat(chosen).to_parquet(dest/'choices.parquet',index=False)
    (dest/'verification.json').write_text(json.dumps(dict(states=len(z),predictions=len(p),largest_target_end_before_training_cut=True,heads=OPTIONS,oracle_uses_future=True),indent=2))


if __name__=='__main__':
    with threadpool_limits(1):run()
