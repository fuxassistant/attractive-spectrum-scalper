"""Estimate protection distances from prior shadow trade paths and distant published POIs."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from numba import njit
from .gru_management import ROOT as BASE, protect, read_births, eligible_births, select_poi, tape, index_at, NS,LAT
from .passive import DEST

ROOT=BASE/'horizon';CAND=('atr','far','far_shift','memory_frozen','memory_daily','memory_weekly','phase_daily','phase_weekly')


@njit(cache=True,nogil=True)
def excursion(data,entry,exit_ns,side,paid):
    raw,t,b,a,seg=data;i=index_at(raw,t,seg,entry);j=index_at(raw,t,seg,exit_ns)
    if i<0 or j<i or seg[i]!=seg[j]:return np.nan,np.nan
    high=0.;giveback=0.
    for k in range(i,j+1):
        mark=side*((b[k] if side==1 else a[k])/10.-paid);high=max(high,mark);giveback=max(giveback,high-mark)
    return high,giveback


def historical(pair):
    day,f=pair;q=tape(day);out=[]
    for r in f.itertuples():
        favorable,drop=excursion(q,r.entry,r.parent_exit,r.side,r.entry_px)
        atr=max(r.atr_prior20,2*r.spread,.1) if np.isfinite(r.atr_prior20) else np.nan
        out.append(dict(day=day,entry=r.entry,mature=r.parent_exit,phase=r.phase,atr=atr,high=favorable,draw=drop,
                        profit=r.parent,norm_high=favorable/atr,norm_draw=drop/atr))
    return out


def calibration(states,calendar):
    cache={};rows=[]
    def estimates(sample,nmin,wmin):
        winners=sample[sample.profit>1e-8]
        if len(sample)<nmin or len(winners)<wmin:return None
        return (max(1.,sample.norm_high.quantile(.75)),max(.5,winners.norm_draw.median()))
    for day,g in states.groupby('day'):
        dt=pd.Timestamp(day,tz='UTC');monday=dt-pd.Timedelta(days=dt.weekday());prior=pd.Timestamp('2026-04-01',tz='UTC')
        for cadence,cutoff in [('daily',dt),('weekly',monday),('frozen',prior)]:
            if cadence=='frozen' and dt<prior:continue
            if cutoff not in cache:
                before=[x for x in calendar if x<str(cutoff.date())][-60:]
                s=states[states.day.isin(before)&states.mature.ge(0)&states.mature.lt(cutoff.value)].dropna(subset=['norm_draw','norm_high','profit'])
                pooled=estimates(s,40,15);cache[cutoff]=(pooled,{})
                for phase in states.phase.unique():
                    z=s[s.phase.eq(phase)];local=estimates(z,12,4);v=pooled
                    if local is not None and pooled is not None:
                        weight=len(z)/(len(z)+30);v=tuple((1-weight)*a+weight*b for a,b in zip(pooled,local))
                    cache[cutoff][1][phase]=(v,len(s),len(z),int(s.mature.max()) if len(s) else -1)
            pooled,local=cache[cutoff]
            for phase in g.phase.unique():
                regional,n,npast,mature=local[phase];assert mature<cutoff.value
                for name,st in [('memory',pooled),('phase',regional)]:
                    if cadence=='frozen' and name=='phase':continue
                    a,b=(np.nan,np.nan) if st is None else st
                    rows.append(dict(day=day,cadence=cadence,arm=name+'_'+cadence,phase=phase,n_train=n,phase_n=npast,
                                     cutoff=cutoff.value,latest=mature,activation_mult=a,width_mult=b))
    return pd.DataFrame(rows)


def policies(pair,memory,births):
    day,g=pair;q=tape(day);by=eligible_births(day,g.symbol.iat[0],births)
    selected=memory[memory.day.eq(day)].set_index(['arm','phase']);out=[]
    for _,r in g.iterrows():
        atr=r.atr;args={};goals={}
        args['atr']=(4*atr,2*atr)
        for key,bank in [('far','clock'),('far_shift','shift')]:
            if np.isfinite(atr):
                goal,dist,pub,source,n=select_poi(by,bank,r.entry,r.entry_px,r.side,4*atr)
            else:goal,dist,pub,source,n=np.nan,np.nan,-1,'',0
            assert pub<=r.entry;args[key]=(dist,2*atr);goals.update({key+'_target':goal,key+'_pub':pub,key+'_source':source})
        for arm in CAND[3:]:
            k=(arm,r.phase)
            if k not in selected.index:args[arm]=(np.nan,np.nan);continue
            v=selected.loc[k];assert v.latest<v.cutoff<=r.entry
            args[arm]=(atr*v.activation_mult,atr*v.width_mult)
        record=dict(day=day,entry=r.entry,phase=r.phase,side=r.side,atr=atr,parent=r.parent,parent_exit=r.parent_exit,
                    parent_max=r.high,parent_draw=r.draw,scale=r.scale,symbol=r.symbol,**goals)
        for arm,(trigger,gap) in args.items():
            value,end,decision,active,why,peak,trough=protect(q,r.entry,r.parent_signal,r.parent_exit,r.side,r.entry_px,trigger,gap)
            record.update({arm:value,arm+'_end':end,arm+'_active':active,arm+'_reason':why,arm+'_distance':trigger,arm+'_width':gap})
        out.append(record)
    return out


def run():
    ROOT.mkdir(exist_ok=True);f=pd.read_parquet(BASE/'paths.parquet');calendar=pd.read_csv(BASE/'calendar.csv').day.to_list()
    source=json.loads((DEST/'protocol.json').read_text())['all_dates'];births=read_births(source)
    if (ROOT/'historical.parquet').exists():states=pd.read_parquet(ROOT/'historical.parquet')
    else:
        with ThreadPoolExecutor(2) as pool:states=pd.DataFrame([r for block in pool.map(historical,f.groupby('day')) for r in block]);states.to_parquet(ROOT/'historical.parquet',index=False)
    mem=calibration(states,calendar);mem.to_parquet(ROOT/'calibration.parquet',index=False)
    c=f.merge(states[['entry','atr','high','draw']],on='entry',validate='one_to_one');groups=sorted(c.groupby('day'),key=lambda p:(p[0]<'2026-06-01',p[0]))
    chunks=[]
    with ThreadPoolExecutor(2) as pool:
        for i,block in enumerate(pool.map(lambda x:policies(x,mem,births),groups),1):
            chunks.extend(block)
            if i%35==0:print(i,len(chunks),flush=True)
    out=pd.DataFrame(chunks).sort_values('entry');assert len(out)==len(f) and out.entry.is_unique
    out.to_parquet(ROOT/'paths.parquet',index=False)


if __name__=='__main__':run()
