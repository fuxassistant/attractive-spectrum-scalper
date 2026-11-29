"""Frozen or walk-forward forecasts of the incremental native value of closing now."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from threadpoolctl import threadpool_limits
from .gru_stop_state import ROOT,BASE,BASIC,CONTEXT,TAPE


def forecasts(f,dates,views=None):
    records=[];timestamp=pd.to_datetime(f.day,utc=True);day=timestamp.astype('int64');monday=day-timestamp.dt.weekday*86400*10**9
    april=pd.Timestamp('2026-04-01',tz='UTC').value;timeline=pd.to_datetime(dates,utc=True).asi8
    edge=((f.close-f.hold)/f.scale).to_numpy();better=edge>1e-8;adverse=f.future_first_g.eq(-1).to_numpy()
    for view,features in (views if views is not None else [('protection',BASIC),('full',BASIC+CONTEXT+TAPE)]):
        x=f[features].copy();phase=x.pop('phase');x['phase2']=phase.eq(2).astype(float);x['phase3']=phase.eq(3).astype(float)
        values=x.to_numpy(float)
        for cadence,group in [('frozen',np.full(len(f),april)),('daily',day.to_numpy()),('weekly',monday.to_numpy())]:
            for cutoff in np.unique(group):
                apply=group==cutoff
                if cadence=='frozen':apply &= day.ge(april).to_numpy()
                train=day.lt(cutoff).to_numpy()&f.mature.lt(cutoff).to_numpy()&np.isfinite(edge)
                before=timeline[timeline<cutoff]
                if cadence!='frozen' and len(before)>90:train &= day.ge(before[-90]).to_numpy()
                n=int(train.sum());z=f.loc[apply,['entry','now','day','mature']].copy();z['view']=view;z['cadence']=cadence;z['cutoff']=cutoff
                z['latest']=int(f.mature[train].max()) if n else -1;z['n_train']=n;z['p_close']=.5;z['ev']=0.;z['clipped_ev']=0.;z['p_risk']=.5
                known=train&f.future_first_g.ne(-2).to_numpy();z['base_cash']=better[train].mean() if n>=10 else .5
                z['base_risk']=adverse[known].mean() if known.sum()>=10 else .5
                if n>=80 and np.unique(better[train]).size==2:
                    dat=x.loc[train];med=dat.median().fillna(0.).to_numpy();iqr=(dat.quantile(.75)-dat.quantile(.25)).replace(0.,1.).fillna(1.).to_numpy()
                    def transform(mask):
                        v=values[mask];missing=~np.isfinite(v);scaled=(np.where(missing,med,v)-med)/iqr
                        return np.column_stack([np.clip(scaled,-5.,5.),missing.astype(float)])
                    a=transform(train);b=transform(apply)
                    z['p_close']=LogisticRegression(C=.15,max_iter=450).fit(a,better[train]).predict_proba(b)[:,1]
                    z['ev']=Ridge(alpha=30.).fit(a,edge[train]).predict(b)
                    z['clipped_ev']=Ridge(alpha=30.).fit(a,np.clip(edge[train],-4.,4.)).predict(b)
                    known_risk=f.loc[train,'future_first_g'].ne(-2).to_numpy()
                    if known_risk.sum()>=80 and np.unique(adverse[train][known_risk]).size==2:
                        z['p_risk']=LogisticRegression(C=.15,max_iter=450).fit(a[known_risk],adverse[train][known_risk]).predict_proba(b)[:,1]
                assert (z.latest<z.cutoff).all() and (z.cutoff<=z.now).all();records.append(z)
    return pd.concat(records,ignore_index=True)


def run():
    f=pd.read_parquet(ROOT/'states.parquet');p=forecasts(f,pd.read_csv(BASE/'calendar.csv').day.to_list());assert not p.duplicated(['entry','view','cadence']).any()
    p.to_parquet(ROOT/'forecasts.parquet',index=False)


if __name__=='__main__':
    with threadpool_limits(1):run()
