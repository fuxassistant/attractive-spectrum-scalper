"""Replay post-entry protection on the original flat-first GC GRU shadow schedule."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from numba import njit
from .paths import OUT, LAT, NS, tape, index_at, eligible_births, read_births, select_poi
from .passive import DEST

ROOT=OUT/'gru_management'; TRACE=OUT.parent/'sixhour_lab/legacy/gc_transfer/seed31_oneway0.225/native_management_trace.parquet'
ARMS=('parent','fixed','vol','poi_be','poi_trail','shift_trail')


@njit(cache=True,nogil=True)
def protect(data,entered,close_send,close_fill,side,paid,threshold,gap):
    raw,t,b,a,seg=data
    first=index_at(raw,t,seg,entered)
    if first<0:return np.nan,-1,-1,-1,-1,np.nan,np.nan
    watch=np.isfinite(threshold);active=-1;high=-np.inf;low=np.inf;floor=-np.inf
    for i in range(first,np.searchsorted(t,close_send)):
        # The market mark and its invalidation are observable only on publication.
        if seg[i]!=seg[first]:
            if watch:return np.nan,-1,-1,active,-1,np.nan,np.nan
            break
        now=max(entered,t[i]);pnl=side*((b[i] if side==1 else a[i])/10.-paid)
        high=max(high,pnl);low=min(low,pnl)
        if not watch:continue
        if active>=0 and pnl<=floor+1e-8:
            arrival=now+LAT;out=index_at(raw,t,seg,arrival)
            if out<first or seg[out]!=seg[first]:return np.nan,arrival,now,active,-1,high,low
            cash=side*((b[out] if side==1 else a[out])/10.-paid)
            return cash,arrival,now,active,1,high,low
        if active<0 and pnl>=threshold-1e-8:active=now
        if active>=0:floor=max(floor,0.,high-gap)
    if close_fill<0:return np.nan,-1,-1,active,-2,high,low
    out=index_at(raw,t,seg,close_fill)
    if out<first or (watch and seg[out]!=seg[first]):return np.nan,-1,-1,active,-1,high,low
    cash=side*((b[out] if side==1 else a[out])/10.-paid)
    return cash,close_fill,close_send,active,0,high,low


def one(pair,births):
    day,g=pair;data=tape(day);raw,t,b,a,seg=data
    g=g.sort_values('available_ms');sym=g.symbol.iat[0];bday=eligible_births(day,sym,births)
    changes=list(g[g.change.ne(0)].itertuples());assert len(changes)%2==0 or not g.parent_day_known.iat[0]
    out=[];mid=(b+a)/20.
    for c in range(0,len(changes),2):
        r=changes[c];last=changes[c+1] if c+1<len(changes) else None
        side=r.position;entered=r.fill_ms*10**6;paid=r.order_price;assert r.previous_position==0 and abs(side)==1
        native=index_at(raw,t,seg,entered);assert native>=0 and np.isclose(paid,(a[native] if side==1 else b[native])/10.,rtol=0,atol=1e-7)
        old=np.nan;close_fill=-1;close_send=g.fill_ms.iat[-1]*10**6+1
        if last is not None:
            assert last.position==0 and last.previous_position==side
            close_fill=last.fill_ms*10**6;close_send=last.available_ms*10**6;old=side*(last.order_price-paid)
            k=index_at(raw,t,seg,close_fill);assert k>=native and np.isclose((b[k] if side==1 else a[k])/10.,last.order_price,rtol=0,atol=1e-7)
        spread=(a[native]-b[native])/10.;scale=np.nan
        l=index_at(raw,t,seg,entered-300*NS)
        if l>=0 and seg[l]==seg[native]:
            ids=t.searchsorted(entered-np.arange(300,-1,-1,dtype='int64')*NS,'right')-1;path=mid[ids]
            scale=max(.1,2*spread,np.median([np.ptp(path[j:j+61]) for j in range(0,300,60)]))
        def ahead(bank):return select_poi(bday,bank,entered,paid,side,max(spread,.5))
        goal,dist,pub,source,support=ahead('clock');other,sdist,spub,ssource,ssupport=ahead('shift')
        assert pub<=entered and spub<=entered
        thresholds=[np.nan,2.,2*scale,dist,dist if np.isfinite(scale) else np.nan,sdist if np.isfinite(scale) else np.nan]
        widths=[np.inf,1.,scale,np.inf,scale,scale]
        rec=dict(day=day,symbol=sym,side=side,entry=entered,entry_px=paid,parent_exit=close_fill,parent_signal=close_send,
                 phase=r.phase,checkpoint=r.checkpoint,spread=spread,scale=scale,atr_prior20=r.atr_prior20,poi=goal,poi_dist=dist,
                 published=pub,poi_source=source,poi_days=support,shift=other,shift_dist=sdist,shift_pub=spub,shift_source=ssource,
                 parent_day_known=g.parent_day_known.iat[0],parent_cash=old)
        for arm,th,gap in zip(ARMS,thresholds,widths):
            cash,end,trigger,activation,reason,hi,lo=protect(data,entered,close_send,close_fill,side,paid,th,gap)
            assert end<0 or end>=entered;assert reason!=1 or (trigger<close_send and activation>=entered and end==trigger+LAT)
            if arm=='parent':assert np.isclose(old,cash,rtol=0,atol=1e-7,equal_nan=True)
            rec.update({arm:cash,arm+'_end':end,arm+'_trigger':trigger,arm+'_active':activation,arm+'_reason':reason,
                        arm+'_max':hi,arm+'_min':lo})
        out.append(rec)
    if g.parent_day_known.iat[0]:assert np.isclose(sum(x['parent'] for x in out),g.parent_day_cash.iat[0],rtol=0,atol=1e-6),(day,out)
    return out


def run():
    ROOT.mkdir(exist_ok=True);trace=pd.read_parquet(TRACE)
    days=json.loads((DEST/'protocol.json').read_text())['all_dates'];assert set(trace.day)<=set(days)
    births=read_births(days);chunks=[]
    calendar=trace.groupby('day',as_index=False).agg(native_parent=('parent_day_cash','first'),parent_known=('parent_day_known','first'),
                clocks=('available_ms','size'));calendar.to_csv(ROOT/'calendar.csv',index=False)
    groups=sorted(trace.groupby('day'),key=lambda z:(z[0]<'2026-06-01',z[0]))
    with ThreadPoolExecutor(2) as pool:
        for i,rows in enumerate(pool.map(lambda p:one(p,births),groups),1):
            chunks.extend(rows)
            if i in (73,len(groups)):
                out=pd.DataFrame(chunks).sort_values(['day','entry']);assert not out.duplicated(['day','entry']).any()
                path=ROOT/('late_paths.parquet' if i==73 else 'paths.parquet');tmp=path.with_suffix('.partial');out.to_parquet(tmp,index=False);tmp.replace(path)
            if i%25==0: print(i,len(chunks),flush=True)


if __name__=='__main__':run()
