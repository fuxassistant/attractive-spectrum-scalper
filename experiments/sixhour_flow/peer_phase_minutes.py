"""Trace old-bar coverage and compare the archived OHLC quote convention on four DOM weeks."""
import json
from shutil import copyfile

import numpy as np
import pandas as pd

from experiments.session_poi_profile.build import boundaries
from experiments.sixhour_lab.phase_range_minutes import SAVE, MIN, ERAS, PHASE, raw_spot
from experiments.sixhour_lab.phase_hybrid import SOURCE, ACTORS
from experiments.sixhour_lab.legacy_gc import DEST as LEGACY
from experiments.sixhour_lab.coverage import bounds
from .peer_phase_native import DEST, NS, NATIVE, materialize, WEEKS


def gaps(raw,ledger):
    times=raw.timestamp_ms.to_numpy();rows=[]
    for (day,ph),group in ledger.groupby(['day','phase']):
        clock=boundaries(day)//1_000_000;i=PHASE.index(ph);start=clock[i];stop=clock[i+1]
        last=pd.Timestamp(day+' 15:30',tz='America/New_York').value//1_000_000
        cut=min(last,stop)-MIN
        begin,finish=times.searchsorted([start,cut]);wanted=(cut-start)//MIN
        if finish-begin==wanted:continue
        holes=np.setdiff1d(np.arange(start,cut,MIN),times[begin:finish]);first=holes[0]
        for r in group.itertuples():
            if r.status=='no_contact' or (r.status=='offered' and r.signal_ms>first):
                rows.append(dict(day=day,phase=ph,organizer=r.organizer,kind=r.kind,status=r.status,missing=len(holes),first_missing_minute=int(first),source=r.venue))
    return rows


def raw_convention(raw):
    allrows=[];spot=raw.set_index('timestamp_ms').sort_index()
    for week in WEEKS:
        for d in pd.date_range(week,periods=5).strftime('%Y-%m-%d'):
            book,_,_=materialize(NATIVE/week,d);_,t,b,a,seg=book
            start,end=boundaries(d)[[1,4]];clock=np.arange(start,end,60*NS)
            j=t.searchsorted(clock,'right')-1;k=t.searchsorted(clock+60*NS-1,'right')-1
            safe=(j>=0)&(k>=j)&(seg[j]>=0)&(seg[j]==seg[k])&(clock-t[j]<=15*NS)&(clock+60*NS-1-t[k]<=15*NS)&(clock+60*NS-1<=t[-1]);stamp=clock[safe]//1_000_000
            prefix=pd.DataFrame(dict(stamp=stamp,day=d,week=week))
            for label,px in [('bid',b/10),('mid',(a+b)/20),('ask',a/10)]:
                prefix[label+'_close']=px[k[safe]];prefix[label+'_open']=px[j[safe]]
            for shift in (-1,0,1):
                ref=spot.reindex(stamp+shift*MIN)
                f=prefix.copy();f['bar_shift']=shift;f['archive_open']=ref.open.to_numpy();f['archive_close']=ref.close.to_numpy();allrows.append(f)
    joined=pd.concat(allrows,ignore_index=True);stats=[]
    for shift,g in joined.groupby('bar_shift'):
        for label in ('open','close'):
            for px in ('bid','mid','ask'):
                err=g['archive_'+label]-g[px+'_'+label]
                stats.append(dict(bar_shift=int(shift),field=label,reference=px,rows=err.count(),median=err.median(),mae=err.abs().mean(),median_abs=err.abs().median(),within_005=err.abs().le(.050000001).mean()))
    return pd.DataFrame(stats)


def run():
    DEST.mkdir(parents=True,exist_ok=True);raw,_=raw_spot();reg=pd.read_parquet(SAVE/'spot_M1_mid_scenario.parquet');bad=gaps(raw,reg)
    for name in ('minute_and_hybrid_receipt.json','m1_tail_gaps.csv'):
        previous=DEST/('pre_fix_'+name)
        if (DEST/name).is_file() and not previous.exists():copyfile(DEST/name,previous)
    pd.DataFrame(bad,columns=['day','phase','organizer','kind','status','missing','first_missing_minute','source']).to_csv(DEST/'m1_tail_gaps.csv',index=False)
    conv=raw_convention(raw);conv.to_csv(DEST/'spot_bar_convention.csv',index=False)
    d=reg[(reg.kind=='edge')&(reg.organizer=='range')&(reg.phase!='Overlap')&reg.status.eq('offered')].copy()
    for tag,end in [('net',''),('lo','_lo'),('hi','_hi')]:d[tag]=np.where(d.phase.eq('NY'),d['pass'+end],d['reflect'+end]);
    below=(d.net<d.lo-1e-8);above=d.net>d.hi+1e-8;samples=d[(below|above)][['day','phase','net','lo','hi']].head(4).to_dict('records')
    lifetime=[]
    for ph,g in d.groupby('phase'):
        g=g[g['pass'].notna()&g.reflect.notna()].sort_values('day');interval=pd.Series(pd.DatetimeIndex(g.day)).diff(252).dt.days
        lifetime.append(dict(phase=ph,median=interval.median(),q90=interval.quantile(.9)))
    clock_audit=[]
    for actor in ACTORS:
        m=pd.read_parquet(LEGACY/actor/'playbook_cases.parquet');m=m[m.day.between('2026-04-01','2026-09-10')].copy();m['actual']=[np.searchsorted(boundaries(day),int(s)*1_000_000,'right')-1 for day,s in zip(m.day,m.signal)]
        clock_audit.extend(dict(actor=actor,old=int(x),actual=int(y),count=len(g)) for (x,y),g in m.groupby(['phase','actual']))
    truth=pd.read_parquet(SOURCE/'quarter_check/frozen_marks.parquet');truth=truth[(truth.source=='sampled')&(truth.origin=='sampled')&(truth.date<='2026-09-10')].set_index('uid')
    admissions=[]
    for p in sorted(SAVE.glob('hybrid_phase_offers*.parquet')):
        v=pd.read_parquet(p).set_index('uid');common=truth.index.intersection(v.index);admissions.append(dict(name=p.name,missing=truth.index.difference(v.index).tolist(),extra=v.index.difference(truth.index).tolist(),common=len(common),cash_mismatch=int(np.sum(~np.isclose(v.loc[common,'normal'],truth.loc[common,'net'],equal_nan=True)))))
    calendars=[];comparisons=[]
    native=pd.read_parquet(SAVE/'native_spot.parquet');native=native[(native.kind=='edge')&(native.source=='second_grid')&(native.phase!='Overlap')]
    for organizer,g in reg[(reg.kind=='edge')&(reg.phase!='Overlap')].groupby('organizer'):
        g=g.copy();g['cash']=np.where(g.phase=='NY',g['pass'],g.reflect);g['cash']=g.cash.mask(g.status.isin(['known_skip_prior_range','no_contact']),0.)
        for era,a,b in ERAS:
            v=g[g.day.between(a,b)]
            for cover in ('registered','full_prior','all_weekdays'):
                cash=v.cash.mask(v.coverage.lt(.985)&(cover!='registered'))
                daily=cash.groupby(v.day).agg(['sum','size','count']);s=daily['sum'].where(daily['size']==daily['count']);s.index=pd.to_datetime(s.index)
                if cover=='all_weekdays':s=s.reindex(pd.bdate_range(a,b))
                wk=s.groupby(s.index.to_period('W')).agg(['sum','count','size']);w=wk['sum'].where(wk['size']==wk['count']);lo,hi=bounds(w)
                calendars.append(dict(era=era,organizer=organizer,coverage=cover,days=len(s),known=s.count(),sum=s.sum(),weeks=len(w),known_weeks=w.count(),median=w.median(),low=lo,high=hi))
        v=native.merge(g,left_on=['date','phase'],right_on=['day','phase'],suffixes=('_native','_bar'))
        v=v[v.status_native.eq('offered')&v.status_bar.eq('offered')].copy();v['delay_s']=(v.signal_ms.astype('int64')*1_000_000-v.signal_ns.astype('int64'))/NS;v['spot']=np.where(v.phase.eq('London'),v.reflect_100,v.pass_100);v['organizer']=organizer
        comparisons.append(v[['date','phase','organizer','center_native','center_bar','outward_native','outward_bar','toward','side','delay_s','cash','spot']])
    pd.DataFrame(calendars).to_csv(DEST/'historical_coverage.csv',index=False);pd.concat(comparisons,ignore_index=True).to_csv(DEST/'spot_minute_contacts.csv',index=False)
    out=dict(tail_gap_count=len(bad),barrier_cash=dict(known=int(d.net.count()),below=int(below.sum()),above=int(above.sum()),examples=samples),history_252=lifetime,clock=clock_audit,admissions=admissions)
    (DEST/'minute_and_hybrid_receipt.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(out);print(conv.query('bar_shift==0').to_string(index=False))


if __name__=='__main__':run()
