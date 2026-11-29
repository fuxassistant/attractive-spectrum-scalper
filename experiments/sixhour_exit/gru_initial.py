"""First adverse invalidation versus the first favorable +2g at actual GC positions."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from numba import njit
from .gru_management import ROOT as BASE,NS,LAT,tape,index_at,read_births,eligible_births,select_poi
from .gru_management_scores import weekly,sum_complete
from .gru_management_detail import drawdown
from .passive import DEST
from .diagnostics import conf

ROOT=BASE/'initial';ARMS=('dollar4','g1','g2','g4','real','real5','shift5')


@njit(cache=True,nogil=True)
def early(data,entry,paid,side,scale,adverse,delay,parent_send,parent_end,parent_cash):
    raw,t,b,a,seg=data;i=index_at(raw,t,seg,entry);start=-1
    if not np.isfinite(scale) or not np.isfinite(adverse):return parent_cash,parent_end,0,-1
    if i<0:return np.nan,-1,-1,-1
    for k in range(i,np.searchsorted(t,parent_send)):
        if seg[k]!=seg[i]:return np.nan,-1,-1,-1
        now=max(entry,t[k]);mark=side*((b[k] if side==1 else a[k])/10.-paid)
        if mark>=2*scale-1e-8:return parent_cash,parent_end,1,now
        if mark>-adverse+1e-8:start=-1
        else:
            if start<0:start=now
            if now-start>=delay:
                j=index_at(raw,t,seg,now+LAT)
                if j<k or seg[j]!=seg[k]:return np.nan,-1,-1,now
                return side*((b[j] if side==1 else a[j])/10.-paid),now+LAT,2,now
    j=index_at(raw,t,seg,parent_end)
    if j<0 or seg[j]!=seg[i]:return np.nan,-1,-1,-1
    return parent_cash,parent_end,0,parent_send


def build(pair,births):
    day,g=pair;data=tape(day);bd=eligible_births(day,g.symbol.iat[0],births);out=[]
    raw,t,b,a,seg=data
    # Unchanged-price publications are valid timer confirmations inside the second.
    actual=t.searchsorted(raw,'right')-1
    every_publication=(raw,raw,b[actual],a[actual],seg[actual])
    for r in g.itertuples():
        scale=r.scale;rear=np.nan;shift=np.nan;pub=-1;spub=-1
        if np.isfinite(scale):
            guard=max(scale,2*r.spread);_,d,pub,_,_=select_poi(bd,'clock',r.entry,r.entry_px,-r.side,guard);rear=d+1.
            _,q,spub,_,_=select_poi(bd,'shift',r.entry,r.entry_px,-r.side,guard);shift=q+1.;assert max(pub,spub)<=r.entry
        rec=dict(day=day,entry=r.entry,side=r.side,parent=r.parent,scale=scale,old_activated=r.vol_active>=0,old_type=r.vol_reason,
                 rear_risk=rear,shift_risk=shift,rear_pub=pub,shift_pub=spub)
        for opt,bar,delay in zip(ARMS,[4.,scale,2*scale,4*scale,rear,rear,shift],[0,0,0,0,0,5*NS,5*NS]):
            quotes=every_publication if delay else data
            cash,end,why,signal=early(quotes,r.entry,r.entry_px,r.side,r.scale,bar,delay,r.parent_signal,r.parent_exit,r.parent)
            if why==2:assert signal<r.parent_signal and end==signal+LAT
            rec.update({opt:cash,opt+'_end':end,opt+'_why':why,opt+'_signal':signal})
        out.append(rec)
    return out


def summarize(f):
    cal=pd.read_csv(BASE/'calendar.csv').set_index('day');d=f.groupby('day')[['parent',*ARMS]].agg(sum_complete).reindex(cal.index);d.loc[~d.index.isin(f.day)]=0.;d=d.where(cal.parent_known,np.nan);stats=[];groups=[]
    for period,low,high in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999'),('sep_after','2026-09-02','9999')]:
        ds=d[(d.index>=low)&(d.index<=high)];w=weekly(ds);known=ds.dropna();wk=w.dropna();candidate=f[f.day.isin(ds.index)]
        for arm in ds:
            base=known[arm];diff=(w[arm]-w.parent).dropna();lo,hi=conf(diff);known_tr=candidate[candidate.parent.notna()&candidate[arm].notna()]
            stats.append(dict(period=period,arm=arm,common_days=len(known),common_weeks=len(wk),own_days=ds[arm].count(),own_weeks=w[arm].count(),cash=base.sum(),
                median_week=wk[arm].median(),positive_weeks=wk[arm].gt(1e-8).sum(),positive_days=base.gt(1e-8).sum(),worst_day=base.min(),dd=drawdown(base),
                without_best3=base.sum()-base.nlargest(3).sum(),common_increment=(base-known.parent).sum(),paired_median=diff.median(),lo=lo,hi=hi))
            if arm=='parent':continue
            cut=known_tr[known_tr[arm+'_why'].eq(2)];
            for name,z in [('all',cut),('future_no_2g',cut[~cut.old_activated&cut.old_type.ge(0)]),('future_2g',cut[cut.old_activated]),('future_uncertain',cut[~cut.old_activated&cut.old_type.lt(0)])]:
                change=z[arm]-z.parent;groups.append(dict(period=period,arm=arm,afterwards=name,n=len(z),saved=change.gt(1e-8).sum(),hurt=change.lt(-1e-8).sum(),
                       positive_original=z.parent.gt(1e-8).sum(),original=z.parent.sum(),early=z[arm].sum(),difference=change.sum(),
                       mean_from_entry_seconds=((z[arm+'_end']-z.entry)/NS).mean()))
    pd.DataFrame(stats).to_csv(ROOT/'accounts.csv',index=False);pd.DataFrame(groups).to_csv(ROOT/'future_decomposition.csv',index=False);d.to_csv(ROOT/'daily.csv')


def run():
    ROOT.mkdir(exist_ok=True);f=pd.read_parquet(BASE/'paths.parquet');births=read_births(json.loads((DEST/'protocol.json').read_text())['all_dates'])
    with ThreadPoolExecutor(2) as pool:out=pd.DataFrame([r for part in pool.map(lambda q:build(q,births),f.groupby('day')) for r in part]);out.to_parquet(ROOT/'paths.parquet',index=False)
    summarize(out);(ROOT/'verification.json').write_text(json.dumps(dict(entries=len(out),risk_barriers_causal=True,disarms_on_first_2g=True),indent=2))


if __name__=='__main__':run()
