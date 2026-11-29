"""Change the gradient to raw cash and equal accumulated weight per past trading day."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from .gru_stop_state import ROOT,BASE,BASIC,CONTEXT,TAPE
from .gru_management_scores import weekly,sum_complete


def run():
    f=pd.read_parquet(ROOT/'states.parquet').set_index('entry');p=pd.read_parquet(ROOT/'forecasts.parquet');dates=pd.read_csv(BASE/'calendar.csv').day.to_list();timeline=pd.to_datetime(dates,utc=True).asi8
    day=pd.to_datetime(f.day,utc=True).astype('int64');y=f.close-f.hold;new=[]
    for view,cols in [('protection',BASIC),('full',BASIC+CONTEXT+TAPE)]:
        x=f[cols].copy();phase=x.pop('phase');x['phase2']=phase.eq(2).astype(float);x['phase3']=phase.eq(3).astype(float)
        for (cadence,cutoff),group in p[p.view.eq(view)].groupby(['cadence','cutoff']):
            idx=group.entry;mask=day.lt(cutoff)&f.mature.lt(cutoff)&y.notna();pre=timeline[timeline<cutoff]
            if cadence!='frozen' and len(pre)>90:mask &= day.ge(pre[-90]);
            assert group.n_train.eq(mask.sum()).all();z=group[['entry','view','cadence','cutoff','n_train','ev']].copy();z['dollar_ev']=0.;z['day_balanced_ev']=0.
            if mask.sum()>=80 and y[mask].gt(1e-8).nunique()>1:
                train=x[mask];med=train.median().fillna(0.);diff=(train.quantile(.75)-train.quantile(.25)).replace(0.,1.).fillna(1.)
                def v(q):return np.column_stack([((q.fillna(med)-med)/diff).clip(-5.,5.).to_numpy(),q.isna().to_numpy(float)])
                a=v(train);b=v(x.loc[idx]);nper=f.day[mask].groupby(f.day[mask]).transform('size');weights=1/nper.to_numpy();weights/=weights.mean()
                z['dollar_ev']=Ridge(alpha=30.).fit(a,y[mask]).predict(b);z['day_balanced_ev']=Ridge(alpha=30.).fit(a,y[mask],sample_weight=weights).predict(b)
            new.append(z)
    forecast=pd.concat(new,ignore_index=True);forecast.to_parquet(ROOT/'dollar_forecasts.parquet',index=False)
    src=pd.read_parquet(BASE/'paths.parquet').set_index('entry');cal=pd.read_csv(BASE/'calendar.csv').set_index('day');rows=[];cash=pd.DataFrame({'day':src.day,'parent':src.parent,'close':src.vol});
    h=src.vol.copy();h.loc[f.index]=f.hold;cash['hold']=h
    for (view,cadence),g in forecast.groupby(['view','cadence']):
        for target in ['ev','dollar_ev','day_balanced_ev']:
            action=g.set_index('entry')[target].reindex(f.index).gt(1e-8);c=src.vol.copy();c.loc[f.index]=f.close.where(action,f.hold);cash[view+'_'+cadence+'_'+target]=c
    days=cash.groupby('day').agg(sum_complete).reindex(dates);days.loc[~days.index.isin(src.day)]=0.;days=days.where(cal.parent_known,np.nan)
    for period,low,hi in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999'),('sep_after','2026-09-02','9999')]:
        d=days[(days.index>=low)&(days.index<=hi)];wk=weekly(d).dropna();known=d.dropna()
        for arm in days:
            rows.append(dict(period=period,arm=arm,common_days=len(known),common_weeks=len(wk),common_sum=known[arm].sum(),common_median=wk[arm].median(),
                      added_vs_hold=(known[arm]-known.hold).sum(),paired_med=(wk[arm]-wk.hold).median(),positive_weeks=wk[arm].gt(1e-8).sum(),
                      positive_days=known[arm].gt(1e-8).sum()))
    pd.DataFrame(rows).to_csv(ROOT/'dollar_accounts.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(1):run()
