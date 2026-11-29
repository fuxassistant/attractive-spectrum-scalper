"""Apply the predicted reach frequency to a physical response on the already open position."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .gru_initial import BASE,ROOT,LAT,tape,index_at
from .gru_management_scores import weekly,sum_complete


def book_targets(pair):
    day,f=pair;raw,t,b,a,seg=tape(day);out=[]
    for r in f.itertuples():
        cash=r.parent;end=r.parent_exit
        if r.vol_active>=0:
            i=index_at(raw,t,seg,r.vol_active);j=index_at(raw,t,seg,r.vol_active+LAT)
            if i>=0 and j>=i and seg[i]==seg[j]:
                cash=r.side*((b[j] if r.side==1 else a[j])/10.-r.entry_px);end=r.vol_active+LAT
            else:cash=np.nan;end=-1
        elif r.vol_reason<0:cash=np.nan;end=-1
        out.append(dict(entry=r.entry,take=cash,take_end=end))
    return out


def run():
    f=pd.read_parquet(BASE/'paths.parquet');cache=ROOT/'contact_take.parquet'
    if not cache.exists():
        with ThreadPoolExecutor(2) as pool:take=pd.DataFrame([r for rows in pool.map(book_targets,f.groupby('day')) for r in rows]);take.to_parquet(cache,index=False)
    data=f.merge(pd.read_parquet(cache),on='entry',validate='one_to_one').merge(pd.read_parquet(ROOT/'paths.parquet',columns=['entry','g2','real5']),on='entry',validate='one_to_one').set_index('entry')
    p=pd.read_parquet(ROOT/'entry_forecasts.parquet').query("view=='entry' and cadence=='daily'").set_index('entry').reindex(data.index)
    cal=pd.read_csv(BASE/'calendar.csv').set_index('day');x=data[['day','parent','g2','real5','take','vol']].copy()
    cold=p.n_train.lt(80);high=(p.p_reach>=.70)&~cold;low=(p.p_reach<=.45)&~cold
    for name,on,act in [('high_take',high,'take'),('high_trail',high,'vol'),('low_risk2g',low,'g2'),('low_risk_poi',low,'real5')]:
        x[name]=data[act].where(on,data.parent)
    x['both']=np.select([high,low],[data['take'],data.real5],default=data.parent);stats=[];roles=[]
    daily=x.groupby('day').agg(sum_complete).reindex(cal.index);daily.loc[~daily.index.isin(data.day)]=0.;daily=daily.where(cal.parent_known,np.nan)
    for tag,lo,hi in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999')]:
        d=daily[(daily.index>=lo)&(daily.index<=hi)];known=d.dropna();w=weekly(d).dropna()
        for arm in d:
            stats.append(dict(period=tag,arm=arm,common_days=len(known),weeks=len(w),cash=known[arm].sum(),weekly=w[arm].median(),delta=(known[arm]-known.parent).sum(),
               paired_median=(w[arm]-w.parent).median(),positive_weeks=w[arm].gt(1e-8).sum()))
        for group,mask in [('high',high),('low',low),('middle',~cold&~high&~low)]:
            z=data[mask&data.day.between(lo,hi)];seen=z[z.scale.notna()&(z.vol_reason.ge(0)|z.vol_active.ge(0))]
            record=dict(period=tag,group=group,entries=len(z),known_reach=len(seen),pred=p.loc[seen.index,'p_reach'].mean(),reached=seen.vol_active.ge(0).mean(),mean_g=z.scale.mean())
            for arm in ['take','vol','g2','real5']:
                y=z[[arm,'parent']].dropna();record[arm+'_n']=len(y);record[arm+'_delta']=(y[arm]-y.parent).sum()
            roles.append(record)
    pd.DataFrame(stats).to_csv(ROOT/'gated_accounts.csv',index=False);pd.DataFrame(roles).to_csv(ROOT/'gated_cohorts.csv',index=False)


if __name__=='__main__':run()
