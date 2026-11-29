"""Separate +2g reach from generic movement, a fixed money target and first direction."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from numba import njit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
from threadpoolctl import threadpool_limits
from .gru_initial import ROOT,BASE,NS,tape,index_at


@njit(cache=True,nogil=True)
def routes(data,entry,send,scale,side):
    raw,t,b,a,seg=data;j=index_at(raw,t,seg,entry);out=np.full((2,2),-2,dtype=np.int64)
    if j<0 or not np.isfinite(scale):return out
    paid=(a[j] if side==1 else b[j])/10.;other=(b[j] if side==1 else a[j])/10.;last=j
    for i in range(j,np.searchsorted(t,send)):
        if seg[i]!=seg[j]:return out
        last=i;now=max(entry,t[i])
        gain=side*((b[i] if side==1 else a[i])/10.-paid);opposite=-side*((a[i] if side==1 else b[i])/10.-other)
        for k,barrier in enumerate((2*scale,4.)):
            if gain>=barrier-1e-8 and out[k,0]==-2:out[k,0]=now
            if opposite>=barrier-1e-8 and out[k,1]==-2:out[k,1]=now
    end=index_at(raw,t,seg,send)
    if end>=j and seg[end]==seg[j]:
        for k in range(2):
            for d in range(2):
                if out[k,d]==-2:out[k,d]=-1
    return out


def day_routes(pair):
    day,f=pair;data=tape(day);out=[]
    for r in f.itertuples():
        m=routes(data,r.entry,r.parent_signal,r.scale,r.side);z=dict(entry=r.entry)
        for k,name in enumerate(('two_g','four_usd')):
            pro,con=m[k]
            z[name+'_pro']=float(pro>=0) if pro!=-2 and r.parent_exit>0 else np.nan
            z[name+'_con']=float(con>=0) if con!=-2 and r.parent_exit>0 else np.nan
            if pro>=0 or con>=0:z[name+'_first']=float(con<0 or (pro>=0 and pro<con)) if r.parent_exit>0 else np.nan
            else:z[name+'_first']=np.nan
        out.append(z)
    return out


def score(f,cal):
    stamps=pd.to_datetime(f.day,utc=True).astype('int64').to_numpy();history=pd.to_datetime(cal,utc=True).asi8
    cutoff=pd.Timestamp('2026-04-01',tz='UTC').value;f=f.assign(log_g=np.log(f.scale),log_spread=np.log(f.spread),atr_g=f.atr_prior20/f.scale,
         phase2=f.phase.eq(2),phase3=f.phase.eq(3));records=[]
    for view,cols in [('scale',['log_g']),('full',['side','phase2','phase3','log_g','log_spread','atr_g'])]:
        values=f[cols].to_numpy(float)
        for b in np.unique(stamps[stamps>=cutoff]):
            app=stamps==b;old=history[history<b];past=(stamps<b)&(f.parent_exit.to_numpy()>0)&(f.parent_exit.to_numpy()<b)
            if len(old)>90:past &= stamps>=old[-90]
            for obj in ('two_g_pro','two_g_con','two_g_first','four_usd_pro','four_usd_con','four_usd_first'):
                yy=f[obj].to_numpy();train=past&np.isfinite(yy);test=app&np.isfinite(yy)
                if train.sum()<80 or test.sum()==0:continue
                a=values[train];med=np.nanmedian(a,axis=0);iqr=np.diff(np.nanquantile(a,[.25,.75],axis=0),axis=0)[0];iqr[iqr<1e-9]=1.
                def prepare(m):
                    v=values[m];na=~np.isfinite(v);return np.column_stack([np.clip((np.where(na,med,v)-med)/iqr,-5,5),na.astype(float)])
                prob=LogisticRegression(C=.15,max_iter=450).fit(prepare(train),yy[train]).predict_proba(prepare(test))[:,1]
                z=f.loc[test,['day','entry','scale','parent']].copy();z['view']=view;z['target']=obj;z['y']=yy[test];z['p']=prob;z['prior']=yy[train].mean();z['latest']=f.parent_exit[train].max();z['cutoff']=b
                assert (z.latest<z.cutoff).all() and (z.cutoff<=z.entry).all();records.append(z)
    predictions=pd.concat(records,ignore_index=True);predictions.to_parquet(ROOT/'target_forecasts.parquet',index=False);rows=[]
    for period,lo,hi in [('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999')]:
        for (view,target),g in predictions[predictions.day.between(lo,hi)].groupby(['view','target']):
            low=g[g.p<=g.p.quantile(.25)];high=g[g.p>=g.p.quantile(.75)]
            rows.append(dict(period=period,view=view,target=target,n=len(g),mean=g.y.mean(),auc=roc_auc_score(g.y,g.p),
                brier=brier_score_loss(g.y,g.p),past=brier_score_loss(g.y,g.prior),low_rate=low.y.mean(),high_rate=high.y.mean(),
                low_parent_pnl=low.parent.mean(),high_parent_pnl=high.parent.mean(),low_g=low.scale.median(),high_g=high.scale.median()))
    pd.DataFrame(rows).to_csv(ROOT/'target_comparison.csv',index=False)


def run():
    f=pd.read_parquet(BASE/'paths.parquet');target=ROOT/'target_routes.parquet'
    if not target.exists():
        with ThreadPoolExecutor(2) as pool:r=pd.DataFrame([v for rows in pool.map(day_routes,f.groupby('day')) for v in rows]);r.to_parquet(target,index=False)
    j=f.merge(pd.read_parquet(target),on='entry',validate='one_to_one');cal=pd.read_csv(BASE/'calendar.csv').day.to_list()
    comparable=j.two_g_pro.notna()&j.scale.notna()&(j.vol_reason.ge(0)|j.vol_active.ge(0))
    assert (j.loc[comparable,'two_g_pro'].eq(1.).to_numpy()==j.loc[comparable,'vol_active'].ge(0).to_numpy()).all()
    score(j,cal)
    (ROOT/'target_audit.json').write_text(json.dumps(dict(entries=len(j),paired_previous_label=int(comparable.sum()),differences=0,
        original_and_inverse_entry_paid_native_spread=True),indent=2))


if __name__=='__main__':
    with threadpool_limits(1):run()
