"""Freeze the old phase-map side, execution and clocks, and gate only on width/0.45."""

import numpy as np
import pandas as pd

from experiments.session_poi_profile.build import boundaries, PHASES
from experiments.sixhour_lab.coverage import bounds
from experiments.sixhour_lab.phase_range_minutes import SAVE, ERAS
from .features import OUT, BASE_OUT, market_folder


DEST=OUT/'width_cost';CIRCLES=(0,4,8,16);COST=.45;DRAWS=512


def minute():
    table=pd.read_parquet(SAVE/'spot_M1_mid_scenario.parquet');table=table[(table.kind=='edge')&(table.phase!='Overlap')].copy()
    rows=table.rename(columns={'day':'date'});rows['width']=rows.previous_range/4;rows['cash']=np.where(rows.phase=='NY',rows['pass'],rows.reflect)
    rows['emitted']=rows.status.eq('offered');rows['prior_ready']=rows.coverage>=.985
    rows['lost']=~rows.status.isin(['offered','no_contact','known_skip_prior_range']);rows['venue']='M1_'+rows.organizer
    return rows[['venue','date','phase','width','prior_ready','lost','emitted','cash']]


def native():
    assert BASE_OUT!=OUT
    quarter=OUT/'quarter_check';marks=pd.read_parquet(quarter/'frozen_marks.parquet');marks=marks[marks.origin=='sampled'].set_index(['source','date','phase']);rows=[]
    for path in sorted((quarter/'days').glob('*.parquet')):
        d=path.stem
        if d<'2026-04-01':continue
        sec=pd.read_parquet(market_folder(d)/'seconds.parquet',columns=['t','bid','ask','seg']);st=sec.t.to_numpy();gr=sec.seg.to_numpy();px=(sec.bid.to_numpy()+sec.ask.to_numpy())/2
        cuts=boundaries(d);last=pd.Timestamp(d+' 15:30',tz='America/New_York').value
        for source,folder in [('sampled',OUT/'edge_first'),('native',OUT/'native_first/levels')]:
            registry=pd.read_parquet(folder/path.name)
            for ph in ('London','NY'):
                k=PHASES.index(ph);prev,start,stop=cuts[k-1:k+2];pre=px[(st>=prev)&(st<start)];ready=len(pre)>0 and np.isfinite(pre).mean()>=.985
                width=(np.nanmax(pre)-np.nanmin(pre))/4 if ready else np.nan
                z=registry[(registry.phase==ph)&(registry.kind=='edge')] if len(registry) else registry
                if len(z):width=z.center.max()/4-z.center.min()/4
                if source=='native' and ready and width>=1. and not len(z):width=np.nan
                before=(st>=start)&(st<min(last,stop));sg=gr[before];lost=not len(sg) or sg[0]<0 or (sg!=sg[0]).any()
                key=(source,d,ph);sent=key in marks.index
                if sent:
                    r=marks.loc[key];assert np.isclose(r.width,width);cash=r.net if r.supported else np.nan;lost=False
                else:cash=np.nan
                rows.append(dict(venue='GC_'+source,date=d,phase=ph,width=width,prior_ready=ready,lost=lost,emitted=sent,cash=cash))
    return pd.DataFrame(rows)


def classify(f,circles,strict):
    threshold=max(1.,COST*circles);width=f.width.to_numpy();large=np.isfinite(width)&(width>=threshold-1e-8);sent=f.emitted.to_numpy()&large
    missing=(large&f.lost.to_numpy()) if strict or f.venue.iat[0].startswith('M1') else np.full(len(f),False)
    if strict:missing|=~f.prior_ready.to_numpy()|(f.prior_ready.to_numpy()&~np.isfinite(width))
    pay=np.where(sent,f.cash,0.);pay[missing]=np.nan
    return pd.DataFrame(dict(date=f.date,phase=f.phase,width=width,sent=sent,pay=pay,unit=np.divide(pay,width,out=np.full_like(pay,np.nan),where=width>0))).reset_index(drop=True)


def account(v,left,right,calendar_kind):
    d=v.groupby('date').agg(orders=('sent','sum'),pay=('pay','sum'),known=('pay','count'),slots=('pay','size'))
    assert (d.slots==2).all();d['pay']=d.pay.where(d.known==2);d.index=pd.to_datetime(d.index)
    if calendar_kind=='all_weekdays':d=d.reindex(pd.bdate_range(left,right))
    week=d.index.to_period('W');w=d.groupby(week).agg(net=('pay','sum'),size=('pay','size'),known=('pay','count'),orders=('orders','sum'))
    w['net']=w.net.where(w.known==w['size']);five=w[w['size']==5].net;fw=five.dropna();full=five.index[~five.isna()];order=v[v.sent]
    lo,hi=bounds(five) if len(five) else (np.nan,np.nan);five_rows=w[(w['size']==5)&w.net.notna()]
    stats=dict(dates=len(d),known_days=int(d.pay.count()),orders=len(order),orders_per_date=len(order)/len(d),active_days=int((d.orders>0).sum()),two_per_day=int((d.orders>=2).sum()),unknown_orders=int(order.pay.isna().sum()),
               net=d.pay.sum(),net_without_best3_dates=d.pay.sum()-d.pay.nlargest(3).sum(),median_all_week=w.net.median(),known_weeks=w.net.count(),five_possible=len(five),five_known=len(fw),five_median=fw.median(),five_positive=int((fw>1e-8).sum()),five_zero=int(fw.abs().lt(1e-8).sum()),five_no_trades=int(five_rows.orders.eq(0).sum()),
               five_worst=fw.min(),five_min_bound=lo,five_max_bound=hi,week_worst=w.net.min(),width_median=order.width.median(),per_known_order=order.pay.mean(),average_width_units=order.unit.mean())
    return stats,full,w


def native_risk():
    marks=pd.read_parquet(OUT/'quarter_check/frozen_marks.parquet');marks=marks[marks.origin.eq('sampled')];rows=[]
    for (source,split),g in marks.groupby(['source','split']):
        for k in CIRCLES:
            f=g[g.width>=max(1.,COST*k)-1e-8].sort_values(['date','decision_ns']);eligible=f[f.net.notna()&f.supported];draws={}
            for d,legs in f.groupby('date'):
                if not (legs.supported&legs.net.notna()).all():continue
                peak=prefix=draw=0.
                for r in legs.itertuples():
                    draw=max(draw,r.draw,peak-prefix+r.mae);peak=max(peak,prefix+r.mfe);prefix+=r.net
                draws[d]=draw
            rows.append(dict(source=source,split=split,circles=k,orders=len(f),known=len(eligible),worst_closed=eligible.net.min(),q95_mae=eligible.mae.quantile(.95),worst_open=eligible.mae.max(),worst_daydraw=max(draws.values(),default=np.nan),median_width=eligible.width.median(),mean_native_spread=eligible.initial_spread.mean()))
    pd.DataFrame(rows).to_csv(DEST/'native_risk.csv',index=False)


def matched(baseline,candidate,full,tag):
    # Support (including zero weeks) is set by the original player before gate selection.
    weeks=pd.DatetimeIndex(baseline.date).to_period('W');eligible=baseline.sent.to_numpy()&weeks.isin(full);offer=baseline[eligible].copy();offer['gate']=candidate.sent.to_numpy()[eligible]
    if not len(full) or not len(offer):return {}
    assert offer.pay.notna().all();offer['quarter']=pd.DatetimeIndex(offer.date).to_period('Q').astype(str);offer['wi']=full.get_indexer(pd.DatetimeIndex(offer.date).to_period('W'))
    rng=np.random.default_rng(63945081);take=np.zeros((len(offer),DRAWS),bool);offer=offer.reset_index(drop=True)
    for _,g in offer.groupby(['quarter','phase']):
        pos=g.index.to_numpy();wanted=int(g.gate.sum())
        if wanted==len(g):take[pos]=True
        elif wanted:
            selected=np.argpartition(rng.random((len(g),DRAWS)),wanted-1,axis=0)[:wanted];take[pos[selected],np.arange(DRAWS)[None,:]]=True
        assert (take[pos].sum(axis=0)==wanted).all()
    matrix=np.column_stack([offer.gate.to_numpy(),take]);cash=np.zeros((len(full),DRAWS+1));units=np.zeros_like(cash)
    np.add.at(cash,offer.wi,matrix*offer.pay.to_numpy()[:,None]);np.add.at(units,offer.wi,matrix*offer.unit.to_numpy()[:,None])
    med=np.median(cash,axis=0);total=cash.sum(axis=0);risk=np.median(units,axis=0)
    return dict(**tag,weeks=len(full),baseline_orders=len(offer),orders=int(offer.gate.sum()),actual_med=med[0],null05=np.quantile(med[1:],.05),null50=np.median(med[1:]),null95=np.quantile(med[1:],.95),at_least_med=int((med[1:]>=med[0]-1e-8).sum()),
                actual_net=total[0],null_net_median=np.median(total[1:]),at_least_net=int((total[1:]>=total[0]-1e-8).sum()),actual_unit_med=risk[0],null_unit_median=np.median(risk[1:]),at_least_unit_med=int((risk[1:]>=risk[0]-1e-8).sum()),draws=DRAWS)


def run():
    DEST.mkdir(exist_ok=True);t=pd.concat([minute(),native()],ignore_index=True);t.to_parquet(DEST/'phase_inputs.parquet',index=False);totals=[];week_rows=[];nulls=[];annual=[]
    for venue,table in t.groupby('venue'):
        eras=ERAS if venue.startswith('M1') else [('spring','2026-04-01','2026-05-31'),('summer','2026-06-01','2026-09-01'),('september','2026-09-02','2026-09-25')]
        for era,left,right in eras:
            f=table[table.date.between(left,right)].sort_values(['date','phase']).reset_index(drop=True)
            for scope in ('operational','strict_inputs'):
                base=classify(f,0,scope=='strict_inputs');_,common,_=account(base,left,right,'all_weekdays')
                for k in CIRCLES:
                    v=classify(f,k,scope=='strict_inputs');tag=dict(venue=venue,era=era,inputs=scope,circles=k)
                    for year,yr in v.groupby(v.date.str[:4]):
                        d=yr.groupby('date').pay.agg(['sum','size','count']);dd=d['sum'].where(d['size']==d['count']);annual.append(dict(**tag,year=year,orders=yr.sent.sum(),known_dates=dd.count(),net=dd.sum(),without_best3=dd.sum()-dd.nlargest(3).sum()))
                    for calendar in ('registered','all_weekdays'):
                        stats,_,w=account(v,left,right,calendar);totals.append(dict(**tag,calendar=calendar,**stats));week_rows.append(w.reset_index(names='week').assign(**tag,calendar=calendar))
                    if k:
                        null=matched(base,v,common,tag)
                        if null:nulls.append(null)
    scores=pd.DataFrame(totals);scores.to_csv(DEST/'scores.csv',index=False);pd.concat(week_rows).to_csv(DEST/'weeks.csv',index=False);pd.DataFrame(nulls).to_csv(DEST/'matched.csv',index=False)
    pd.DataFrame(annual).to_csv(DEST/'annual.csv',index=False);native_risk()
    gc=scores.query("venue=='GC_sampled' and inputs=='operational' and calendar=='registered' and circles==0").set_index('era');assert gc.orders.to_dict()=={'spring':56,'summer':94,'september':19};assert np.isclose(gc.at['summer','net'],164.2) and np.isclose(gc.at['summer','five_median'],17.8) and np.isclose(gc.at['september','five_median'],-8.3)
    print('phase widths complete',len(scores),len(nulls),flush=True)


if __name__=='__main__':run()
