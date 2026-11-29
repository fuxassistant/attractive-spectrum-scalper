"""Executable delayed decisions in seconds and in a new local price excursion."""
import json
import numpy as np
import pandas as pd
from numba import njit
from .gru_stop_state import ROOT,BASE,NS,LAT,tape,index_at
from .gru_management_scores import weekly,sum_complete
from .diagnostics import conf

DURATIONS=(3,30,180,900)


@njit(cache=True,nogil=True)
def delay_cash(data,now,send,side,paid):
    raw,t,b,a,seg=data;i=index_at(raw,t,seg,now);j=index_at(raw,t,seg,send+LAT)
    if i<0 or j<i or seg[j]!=seg[i]:return np.nan,-1
    return side*((b[j] if side==1 else a[j])/10.-paid),send+LAT


@njit(cache=True,nogil=True)
def retest(data,now,parent_send,parent_fill,parent_cash,side,paid,scale,mult):
    raw,t,b,a,seg=data;i=index_at(raw,t,seg,now)
    if i<0:return np.nan,-1,-1
    base=(b[i] if side==1 else a[i])/10.;sp=(a[i]-b[i])/10.;bad=max(2*sp,scale*mult);good=max(2*sp,scale)
    for k in range(i+1,np.searchsorted(t,parent_send)):
        if seg[k]!=seg[i]:return np.nan,-1,-1
        change=side*((b[k] if side==1 else a[k])/10.-base)
        if change>=good-1e-8:return parent_cash,parent_fill,1
        if change<=-bad+1e-8:
            cash,end=delay_cash(data,now,t[k],side,paid);return cash,end,2
    if parent_fill<0:return np.nan,-1,-1
    k=index_at(raw,t,seg,parent_fill)
    if k<0 or seg[k]!=seg[i]:return np.nan,-1,-1
    return parent_cash,parent_fill,0


def run():
    states=pd.read_parquet(ROOT/'states.parquet');all_paths=pd.read_parquet(BASE/'paths.parquet');z=all_paths[all_paths.entry.isin(states.entry)]
    out=[]
    for date,g in z.groupby('day'):
        data=tape(date)
        for r in g.itertuples():
            now=r.vol_trigger;rec=dict(day=date,entry=r.entry,now=now,close=r.vol,hold=r.parent)
            cash,end=delay_cash(data,now,now,r.side,r.entry_px);assert np.isclose(cash,r.vol,equal_nan=True)
            for sec in DURATIONS:
                desired=now+sec*NS;k='sec'+str(sec)
                if desired<r.parent_signal:amt,stop=delay_cash(data,now,desired,r.side,r.entry_px)
                elif r.parent_exit>=0:amt,stop=delay_cash(data,now,r.parent_signal,r.side,r.entry_px)
                else:amt,stop=np.nan,-1
                rec[k]=amt;rec[k+'_end']=stop
            for name,m in [('half_g',.5),('one_g',1.)]:
                val,ends,reason=retest(data,now,r.parent_signal,r.parent_exit,r.parent,r.side,r.entry_px,r.scale,m)
                rec[name]=val;rec[name+'_end']=ends;rec[name+'_reason']=reason
            out.append(rec)
    out=pd.DataFrame(out);assert len(out)==len(states);out.to_parquet(ROOT/'wait_paths.parquet',index=False)
    summarize(out,all_paths)


def summarize(out,all_paths):
    f=all_paths.set_index('entry');z=out.set_index('entry');cal=pd.read_csv(BASE/'calendar.csv').set_index('day')
    candidates=['hold','close',*['sec'+str(n) for n in DURATIONS],'half_g','one_g'];cash=pd.DataFrame({'parent':f.parent,'day':f.day})
    for name in candidates:
        c=f.vol.copy();c.loc[z.index]=z[name];cash[name]=c
    ds=cash.groupby('day').agg(sum_complete).reindex(cal.index);ds.loc[~ds.index.isin(f.day)]=0.;ds=ds.where(cal.parent_known,np.nan);res=[];cohort=[]
    for period,low,high in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999'),('sep_after','2026-09-02','9999')]:
        d=ds[(ds.index>=low)&(ds.index<=high)];w=weekly(d);known=d.dropna();wk=w.dropna();events=z[z.day.between(low,high)]
        for name in candidates:
            gain=events[name]-events.close;gain_hold=events[name]-events.hold;delta=(w[name]-w.close).dropna();l,h=conf(delta)
            res.append(dict(period=period,arm=name,all_days=len(d),own_days=d[name].count(),own_weeks=w[name].count(),common_days=len(known),common_weeks=len(wk),
                      common_sum=known[name].sum(),common_med=wk[name].median(),common_positive_weeks=(wk[name]>1e-8).sum(),common_positive_days=(known[name]>1e-8).sum(),
                      common_gain_close=(known[name]-known.close).sum(),common_gain_hold=(known[name]-known.hold).sum(),paired_med_close=delta.median(),paired_lo=l,paired_hi=h))
            cohort.append(dict(period=period,arm=name,events=len(events),known=gain.count(),improved=int(gain.gt(1e-8).sum()),worsened=int(gain.lt(-1e-8).sum()),
                        equal=int(gain.abs().le(1e-8).sum()),mean_from_close=gain.mean(),total_from_close=gain.sum(),mean_from_hold=gain_hold.mean(),
                        favorable=(events[name+'_reason']==1).sum() if name in ('half_g','one_g') else np.nan,
                        adverse=(events[name+'_reason']==2).sum() if name in ('half_g','one_g') else np.nan))
    pd.DataFrame(res).to_csv(ROOT/'wait_accounts.csv',index=False);pd.DataFrame(cohort).to_csv(ROOT/'wait_cohorts.csv',index=False)
    (ROOT/'wait_verification.json').write_text(json.dumps(dict(states=len(out),same_native_close_verified=True,wait_receives_parent_order_priority=True),indent=2))


if __name__=='__main__':run()
