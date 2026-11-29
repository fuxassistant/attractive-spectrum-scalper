"""Observable current GC position just before submitting a volatility-trailing exit."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import numpy as np
import pandas as pd
from numba import njit
from experiments.sixhour_flow.features import trades_source
from .gru_management import ROOT as BASE,tape,index_at,NS,LAT

PRIMARY=BASE/'stop_decision'
CANONICAL=os.environ.get('GC_EXIT_CANONICAL_PRINTS')=='1'
ROOT=PRIMARY/'canonical' if CANONICAL else PRIMARY
BASIC=['side','phase','log_g','log_spread','mark_g','best_g','giveback_g','age','age_active']
CONTEXT=['atr_g','poi_known','goal_g','zone_dist_g','in_zone','already_reached','prior_approaches','spaced_retests','past_dwell_s','approach_age','recovery_from_low_g','recent_leg_g']
TAPE=[f'{f}{w}' for w in (5,30,120) for f in ('move','eff','rge','vol','signed','prints','near','spread','spread_churn','turns')]


@njit(cache=True,nogil=True)
def spaced(stamps,mid,center,scale):
    n=0;last=-1;armed=True
    for i in range(len(mid)):
        distance=abs(mid[i]-center)-.5
        if not armed and distance>=.5*scale-1e-8 and stamps[i]-last>=10*NS:armed=True
        if armed and distance<=1e-8:n+=1;last=stamps[i];armed=False
    return max(0,n-1)


@njit(cache=True,nogil=True)
def first_risk(data,now,terminal,side,scale):
    raw,t,b,a,seg=data;j=index_at(raw,t,seg,now);end=index_at(raw,t,seg,terminal)
    if j<0:return -2
    initial=(b[j] if side==1 else a[j])/10.;right=np.searchsorted(t,terminal,'right') if terminal>=0 else j
    for k in range(j+1,right):
        if seg[k]!=seg[j]:return -2
        change=side*((b[k] if side==1 else a[k])/10.-initial)
        if change<=-scale+1e-8:return -1
        if change>=scale-1e-8:return 1
    return 0 if end>=j and seg[end]==seg[j] else -2


def make_state(r,now,data,tr,limit=None):
    raw,t,b,a,seg=data;j=index_at(raw,t,seg,now);i=index_at(raw,t,seg,r.entry)
    assert i>=0 and j>=i and seg[i]==seg[j] and r.vol_active<=now and r.published<=r.entry
    # limit explicitly cuts off future quote/print rows for the prefix audit.
    if limit is not None:
        right=t.searchsorted(limit,'right');t=t[:right];b=b[:right];a=a[:right];seg=seg[:right]
        raw=raw[:raw.searchsorted(limit,'right')]
        if tr is not None:tr=tuple(x[:tr[0].searchsorted(limit,'right')] for x in tr)
    scale=r.scale;side=r.side;liq=(b[i:j+1] if side==1 else a[i:j+1])/10.;marks=side*(liq-r.entry_px)
    stamp=np.maximum(t[i:j+1],r.entry);mid=(a[i:j+1]+b[i:j+1])/20.;last=(a[j]+b[j])/20.;spread=(a[j]-b[j])/10.
    high=marks.max();mark=marks[-1];age=(now-r.entry)/NS
    result=dict(side=side,phase=r.phase,log_g=np.log(scale),log_spread=np.log(spread),mark_g=mark/scale,best_g=high/scale,
       giveback_g=(high-mark)/scale,age=np.log1p(age),age_active=np.log1p((now-r.vol_active)/NS),atr_g=r.atr_prior20/scale,
       poi_known=float(np.isfinite(r.poi)),goal_g=r.poi_dist/scale,zone_dist_g=side*(r.poi-last)/scale,
       recovery_from_low_g=(mark-marks.min())/scale,recent_leg_g=side*(last-mid[0])/scale)
    if np.isfinite(r.poi):
        center=r.poi+side*.5;within=np.abs(mid-center)<=.5+1e-8
        edges=np.flatnonzero(within&~np.r_[False,within[:-1]]);ends=np.r_[stamp[1:],now]
        # Prior visits are distinct runs separated by actual exits; a current visit is marked separately.
        result.update(in_zone=float(within[-1]),already_reached=float((side*(liq-r.poi)>=-1e-8).any()),
           prior_approaches=np.log1p(max(len(edges)-int(within[-1]),0)),spaced_retests=float(spaced(stamp,mid,center,scale)),past_dwell_s=np.log1p(((ends-stamp)[within]).sum()/NS),
           approach_age=np.log1p((now-stamp[edges[-1]])/NS) if len(edges) else np.nan)
    for w in (5,30,120):
        st=now-w*NS;l=index_at(raw,t,seg,st)
        if l<0 or seg[l]!=seg[j]:continue
        ids=t.searchsorted(now-np.arange(w,-1,-1)*NS,'right')-1;y=(b[ids]+a[ids])/20.;sp=(a[ids]-b[ids])/10.;dy=np.diff(y);n=dy[dy!=0]
        move=side*(y[-1]-y[0]);result.update({f'move{w}':move/scale,f'eff{w}':move/max(.05,np.abs(dy).sum()),
             f'rge{w}':np.ptp(y)/scale,f'spread{w}':sp.mean()/scale,f'spread_churn{w}':np.mean(np.abs(np.diff(sp))>.05),
             f'turns{w}':np.log1p((n[1:]*n[:-1]<0).sum())})
        if tr is not None:
            tt,qty,px,ag=tr;lo,hi=tt.searchsorted([st,now],'right');sizes=qty[lo:hi];sign=ag[lo:hi];v=int(sizes.sum());signed=int(sizes[sign==66].sum())-int(sizes[sign==65].sum())
            result.update({f'vol{w}':np.log1p(v),f'signed{w}':side*signed/max(1,v),f'prints{w}':np.log1p(hi-lo),
                       f'near{w}':sizes[np.abs(px[lo:hi]-(r.poi+side*.5))<=.5+1e-8].sum()/max(1,v) if np.isfinite(r.poi) else np.nan})
    return result


def one(pair,checked):
    day,f=pair;data=tape(day);tt=trades_source(day);tr=None
    if CANONICAL and day=='2026-07-03':tt=BASE.parent.parent/'sixhour_forward/inputs/prints/2026-07-03.parquet'
    if tt.exists():
        q=pd.read_parquet(tt,columns=['ts_recv','size','price','side']);assert q.ts_recv.is_monotonic_increasing
        tr=tuple(q[k].to_numpy() for k in ['ts_recv','size','price','side'])
    rows=[]
    for r in f.itertuples():
        now=r.vol_trigger;x=make_state(r,now,data,tr)
        if day in checked:
            trimmed=make_state(r,now,data,tr,now);assert x.keys()==trimmed.keys() and np.allclose(list(x.values()),list(trimmed.values()),equal_nan=True)
        rows.append(dict(day=day,entry=r.entry,now=now,active=r.vol_active,close=r.vol,hold=r.parent,close_end=r.vol_end,hold_end=r.parent_exit,
                         future_first_g=first_risk(data,now,r.parent_exit,r.side,r.scale),
                         mature=max(r.vol_end,r.parent_exit),scale=r.scale,**x))
    return rows


def run():
    ROOT.mkdir(exist_ok=True);f=pd.read_parquet(BASE/'paths.parquet');z=f[f.vol_trigger.ge(0)&f.vol_reason.ne(0)&f.vol_active.ge(0)]
    assert (z.vol_trigger<z.parent_signal).all();rng=np.random.default_rng(22291126);days=sorted(z.day.unique());checked=sorted(rng.choice(days,8,replace=False))
    path=ROOT/'states.parquet'
    if path.exists() and 'future_first_g' not in pd.read_parquet(path).columns:
        out=pd.read_parquet(path)
        def supplement(pair):
            day,part=pair;d=tape(day);raw,t,b,a,seg=d;ret=[]
            for r in part.itertuples():
                obs=r.vol_trigger;i=index_at(raw,t,seg,r.entry);j=index_at(raw,t,seg,obs);cnt=np.nan
                if np.isfinite(r.poi):
                    path_mid=(b[i:j+1]+a[i:j+1])/20.;st=np.maximum(t[i:j+1],r.entry);cnt=spaced(st,path_mid,r.poi+r.side*.5,r.scale)
                    if day in checked:
                        cutoff=t.searchsorted(obs,'right');cut_t=t[:cutoff];cut_i=cut_t.searchsorted(r.entry,'right')-1
                        assert cnt==spaced(np.maximum(cut_t[cut_i:],r.entry),(b[:cutoff][cut_i:]+a[:cutoff][cut_i:])/20.,r.poi+r.side*.5,r.scale)
                ret.append(dict(entry=r.entry,spaced_retests=cnt,future_first_g=first_risk(d,obs,r.parent_exit,r.side,r.scale)))
            return ret
        with ThreadPoolExecutor(2) as pool:supp=pd.DataFrame([r for block in pool.map(supplement,z.groupby('day')) for r in block])
        out=out.merge(supp,on='entry',validate='one_to_one')
    else:
        with ThreadPoolExecutor(2) as pool:out=pd.DataFrame([r for block in pool.map(lambda p:one(p,checked),z.groupby('day')) for r in block])
    assert out.entry.is_unique and (out.active<=out.now).all() and len(out)==len(z)
    tmp=path.with_suffix('.partial');out.to_parquet(tmp,index=False);tmp.replace(path);(ROOT/'prefix_audit.json').write_text(json.dumps(dict(states=len(out),
          dates=checked,states_checked=int(out.day.isin(checked).sum()),numeric_fields=len(BASIC+CONTEXT+TAPE),prefix_mismatches=0,
          missing_close=int(out.close.isna().sum()),missing_hold=int(out.hold.isna().sum())),indent=2))


if __name__=='__main__':run()
