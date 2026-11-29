"""Translate genuine published prices and rebuild the local map and its visit sequence."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.small_take_player.inputs import folder
from sklearn.linear_model import Ridge
from .gru_stop_mosaic import visits,COLUMNS
from .gru_stop_runtime import ROOT as RUNTIME,CANON,BASE,CLOCK,TREND,BRICKS,LEVEL
from .gru_stop_state import BASIC,CONTEXT,TAPE,NS
from .gru_management import eligible_births,read_births
from .gru_management_scores import sum_complete,weekly
from .passive import DEST

ROOT=RUNTIME/'price_null';SHIFTS=(-2.,-1.,-.5,0.,.5,1.,2.)


def offset_map(pair,births):
    day,f=pair;market=folder(day) if day!='2026-07-03' else BASE.parent.parent/'sixhour_flow/july03/map'/day
    sec=pd.read_parquet(market/'seconds.parquet',columns=['t','seg','bid','ask']);t=sec.t.to_numpy();seg=sec.seg.to_numpy();mid=(sec.bid.to_numpy()+sec.ask.to_numpy())/2.
    old=eligible_births(day,f.symbol.iat[0],births);old=old[old.bank.eq('clock')];minimum=old.groupby('bin').published.min();low=int(minimum.index.min()) if len(minimum) else 0
    pub=np.full(int(minimum.index.max())-low+1 if len(minimum) else 1,np.iinfo(np.int64).max,np.int64)
    if len(minimum):pub[minimum.index.to_numpy(dtype=int)-low]=minimum.to_numpy(dtype='int64')
    rows=[]
    for r in f.itertuples():
        i=t.searchsorted(r.now,'right')-1;origin=r.entry_px+r.side*r.mark_g*r.scale;spread=np.exp(r.log_spread);current=origin+r.side*.5*spread;guard=max(.5,spread)
        past=old[old.published.le(r.now)];bins=past.bin.to_numpy(dtype=int);dates=past.day.to_numpy();clock=past.published.to_numpy();ok=i>=0 and seg[i]>=0 and r.now-t[i]<NS
        if ok:
            j=t.searchsorted(r.now-3600*NS,'right');bad=np.flatnonzero(seg[j:i+1]!=seg[i]);left=j+bad[-1]+1 if len(bad) else j;tt=t[left:i+1];yy=mid[left:i+1]
        for shift in SHIFTS:
            centers=.5*bins+shift;record=dict(entry=r.entry,shift=shift);front=np.nan;back=np.nan
            for side,tag in [(r.side,'goal'),(-r.side,'rear')]:
                d=side*(centers-origin)-.5;admit=d>=guard-1e-8;clear=np.nan;stamp=-1;support=0
                if admit.any():
                    clear=d[admit].min();at_level=np.abs(d-clear)<1e-8;stamp=clock[at_level].max();support=len(np.unique(dates[at_level]))
                    assert stamp<=r.now
                record['real_near_'+tag]=clear/r.scale;record['real_'+tag+'_age']=np.log1p((r.now-stamp)/(60*NS)) if stamp>=0 else np.nan;record['real_'+tag+'_days']=support
                if tag=='goal':
                    front=clear;record['real_front_new']=float(stamp>r.entry) if stamp>=0 else np.nan
                    record['goal_center']=origin+side*(clear+.5) if stamp>=0 else np.nan
                else:back=clear
            record['real_local_zones']=np.log1p(len(np.unique(bins[np.abs(centers-current)<=r.scale])))
            record['real_clearance_ratio']=front/(front+back) if np.isfinite(front+back) else np.nan
            if ok:
                tm,bb=visits(tt,yy-shift,pub,low,max(1.,r.scale/2));n=len(bb);c=.5*bb+shift
                ft=dict(seconds=np.log1p(len(tt)),count=np.log1p(n),distinct=np.log1p(len(np.unique(bb))),repeats=np.log1p(n-len(np.unique(bb))))
                if n:
                    assert (pub[bb-low]<=tm).all();ft.update(since=np.log1p((r.now-tm[-1])/NS),last_distance=r.side*(yy[-1]-c[-1])/r.scale)
                move=r.side*np.diff(c)/r.scale;dt=np.diff(tm)/NS
                for k in range(1,min(3,len(move))+1):ft['leg'+str(k)]=move[-k];ft['time'+str(k)]=np.log1p(dt[-k])
                if len(move)>=2:ft.update(amplitude_change=np.log(abs(move[-1]/move[-2])),time_change=np.log(dt[-1]/dt[-2]),same_way=float(move[-1]*move[-2]>0))
                if len(move)>=3:ft['advance3']=move[-3:].sum()
                record.update({'m_clock_'+k:v for k,v in ft.items()})
            rows.append(record)
    return rows


def cash_forecasts(data,dates,cols):
    day=pd.to_datetime(data.day,utc=True).astype('int64');group_week=day-pd.to_datetime(data.day,utc=True).dt.weekday*86400*10**9
    timeline=pd.to_datetime(dates,utc=True).asi8;april=pd.Timestamp('2026-04-01',tz='UTC').value;cash=(data.close-data.hold)/data.scale;records=[]
    x=data[cols].copy();phase=x.pop('phase');x['phase2']=phase.eq(2).astype(float);x['phase3']=phase.eq(3).astype(float)
    for cadence,group in [('frozen',np.full(len(data),april)),('daily',day.to_numpy()),('weekly',group_week.to_numpy())]:
        for cutoff in np.unique(group):
            apply=group==cutoff
            if cadence=='frozen':apply &= day.ge(april).to_numpy()
            use=day.lt(cutoff)&data.mature.lt(cutoff)&cash.notna();past=timeline[timeline<cutoff]
            if cadence!='frozen' and len(past)>90:use &= day.ge(past[-90])
            z=data.loc[apply,['entry','now','day']].copy();z['cadence']=cadence;z['cutoff']=cutoff;z['n_train']=int(use.sum());z['latest']=data.mature[use].max() if use.any() else -1;z['ev']=0.
            if use.sum()>=80 and cash[use].gt(1e-8).nunique()>1:
                train=x[use];med=train.median().fillna(0.);diff=(train.quantile(.75)-train.quantile(.25)).replace(0.,1.).fillna(1.)
                def mat(v):return np.column_stack([((v.fillna(med)-med)/diff).clip(-5.,5.).to_numpy(),v.isna().to_numpy(float)])
                z['ev']=Ridge(alpha=30.).fit(mat(train),cash[use].to_numpy()).predict(mat(x[apply]))
            assert (z.latest<z.cutoff).all() and (z.cutoff<=z.now).all();records.append(z)
    return pd.concat(records,ignore_index=True)


def run():
    ROOT.mkdir(exist_ok=True);f=pd.read_parquet(CANON/'states.parquet');g=pd.read_parquet(BASE/'paths.parquet',columns=['entry','symbol','entry_px']);cal=pd.read_csv(BASE/'calendar.csv').set_index('day');s=f.merge(g,on='entry',validate='one_to_one')
    if (ROOT/'features.parquet').exists():panel=pd.read_parquet(ROOT/'features.parquet')
    else:
        archive=json.loads((DEST/'protocol.json').read_text())['all_dates'];births=read_births(archive)
        with ThreadPoolExecutor(2) as pool:panel=pd.DataFrame([r for u in pool.map(lambda pair:offset_map(pair,births),s.groupby('day')) for r in u]);panel.to_parquet(ROOT/'features.parquet',index=False)
    rt=pd.read_parquet(RUNTIME/'features.parquet');m=pd.read_parquet(RUNTIME/'mosaic/features.parquet');geo=['real_'+c for c in LEVEL]+['m_clock_'+k for k in COLUMNS]
    old=rt.merge(m,on='entry').set_index('entry').sort_index();zero=panel[panel['shift'].eq(0)].set_index('entry').sort_index()
    np.testing.assert_allclose(old[geo].to_numpy(),zero[geo].to_numpy(),atol=1e-8,equal_nan=True);probes=[];x=f.merge(rt[['entry',*CLOCK,*TREND,*BRICKS]],on='entry',validate='one_to_one')
    cols=BASIC+CONTEXT+TAPE+CLOCK+TREND+BRICKS+geo
    for shift,features in panel.groupby('shift'):
        data=x.merge(features,on='entry',validate='one_to_one');path=ROOT/('forecast_'+str(shift)+'.parquet')
        if path.exists():pr=pd.read_parquet(path)
        else:pr=cash_forecasts(data,cal.index.to_list(),cols);pr.to_parquet(path,index=False)
        pr['shift']=shift;probes.append(pr);print(shift,len(pr),flush=True)
    joined=pd.concat(probes,ignore_index=True);reference=pd.read_parquet(RUNTIME/'mosaic/forecasts.parquet').query("view=='real_sequence'")
    j=joined[joined['shift'].eq(0)].merge(reference[['entry','cadence','ev']],on=['entry','cadence'],validate='one_to_one',suffixes=('','_prior'));assert np.allclose(j.ev,j.ev_prior,rtol=0,atol=1e-7)
    parent=pd.read_parquet(BASE/'paths.parquet').set_index('entry');st=f.set_index('entry');money=pd.DataFrame({'parent':parent.parent,'close':parent.vol,'day':parent.day});hold=parent.vol.copy();hold.loc[st.index]=st.hold;money['hold']=hold;agreement=[]
    for (shift,cadence),o in joined.groupby(['shift','cadence']):
        act=o.set_index('entry').ev.reindex(st.index).gt(1e-8);v=parent.vol.copy();v.loc[st.index]=st.close.where(act,st.hold);key=cadence+'_'+str(shift);money[key]=v
        ref=joined[joined['shift'].eq(0)&joined.cadence.eq(cadence)].set_index('entry').ev.reindex(st.index).gt(1e-8)
        price=panel[panel['shift'].eq(shift)].set_index('entry').reindex(zero.index);both=price.goal_center.notna()&zero.goal_center.notna();agreement.append(dict(shift=shift,cadence=cadence,
             overlap_target=int(both.sum()),same_target=int((both&(price.goal_center-zero.goal_center).abs().lt(1e-8)).sum()),same_decision=(act==ref).mean(),changed_decisions=int((act!=ref).sum())))
    daily=money.groupby('day').agg(sum_complete).reindex(cal.index);daily.loc[~daily.index.isin(parent.day)]=0.;daily=daily.where(cal.parent_known,np.nan);stats=[]
    for tag,lo,hi in [('all','0000','9999'),('apr_may','2026-04-01','2026-05-31'),('late','2026-06-01','9999')]:
        d=daily[(daily.index>=lo)&(daily.index<=hi)];known=d.dropna();w=weekly(d).dropna()
        for key in d:
            stats.append(dict(period=tag,arm=key,days=len(known),weeks=len(w),cash=known[key].sum(),median_week=w[key].median(),delta_hold=(known[key]-known.hold).sum(),
                              paired_med=(w[key]-w.hold).median(),positive_days=known[key].gt(1e-8).sum(),positive_weeks=w[key].gt(1e-8).sum()))
    pd.DataFrame(agreement).to_csv(ROOT/'agreement.csv',index=False);pd.DataFrame(stats).to_csv(ROOT/'accounts.csv',index=False)
    (ROOT/'verification.json').write_text(json.dumps(dict(shifts=SHIFTS,states=len(f),zero_shift_features_equal=True,legacy_predictions=len(j),
       max_abs_zero_forecast=float((j.ev-j.ev_prior).abs().max()),source_before_visit=True),indent=2))


if __name__=='__main__':
    with threadpool_limits(1):run()
