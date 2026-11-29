"""Audit action timestamps and recalculate prefix state from the native uncompressed BBO."""
import json
import numpy as np
import pandas as pd

from experiments.small_take_player.inputs import book
from .paths import OUT, BASE, ARMS, NS, LAT, read_births, catalog


def run():
    f=pd.read_parquet(OUT/'paths.parquet');fore=pd.read_parquet(OUT/'predictions.parquet')
    assert not f.duplicated(['id','cap']).any()
    original=pd.read_parquet(BASE/'contact_orders.parquet').query('radius==4 and (cap==4 or cap>20)')
    paired=f.merge(original[['id','cap','pnl','end','status']],on=['id','cap'],validate='one_to_one')
    assert np.allclose(paired.close,paired.pnl,equal_nan=True) and (paired.close_end==paired.end).all()
    assert (paired.base_status==paired.status).all()
    for arm in ARMS:
        good=f[arm].notna(); assert (f.loc[good,arm+'_end']>=f.loc[good,'signal']+2*LAT).all()
    future=f.published.ge(0)&f.published.gt(f.contact);assert not future.any()
    for arm in ['next','trail']:
        assert (fore['last_'+arm]<fore.cutoff).all() and (fore.cutoff<=fore.contact).all()
    origins=pd.read_parquet(BASE.parent/'poi_return_trend/events.parquet',columns=['event_id','symbol'])
    selected=f.query("cap==4 and contact>=0 and split=='test'").merge(origins,left_on='id',right_on='event_id',validate='one_to_one')
    selected['week']=pd.to_datetime(selected.day).dt.to_period('W-SUN').astype(str)
    weeks=np.random.default_rng(11292026).choice(np.sort(selected.week.unique()),4,replace=False)
    selected=selected[selected.week.isin(weeks)]
    birth=read_births(catalog());fields=[];n=0;maxerr=0.
    for day,day_rows in selected.groupby('day'):
        q=book(day);raw=q.available_ns.to_numpy();bid=q.bid_nano.to_numpy()/1e9;ask=q.ask_nano.to_numpy()/1e9
        for r in day_rows.itertuples():
            n+=1
            # Only published quote rows and zone records up to the action are accessible below.
            count=raw.searchsorted(r.contact,'right');t=raw[:count];b=bid[:count];a=ask[:count]
            i=t.searchsorted(r.signal+LAT,'right')-1;j=len(t)-1
            paid=a[i] if r.side==1 else b[i];liq=b if r.side==1 else a
            pnl_prefix=r.side*(liq[i:]-paid);gain=pnl_prefix[-1]
            ref=dict(entry_px=paid,decision_mark=liq[j],gain=gain,spread=a[j]-b[j],
                     giveback=pnl_prefix.max()-gain,mae=max(0.,-pnl_prefix.min()))
            for s in (5,30,120,300):
                if not np.isfinite(getattr(r,'range'+str(s))):continue
                grid=r.contact-np.arange(s,-1,-1)*NS;k=t.searchsorted(grid,'right')-1;v=(b[k]+a[k])/2
                ref['range'+str(s)]=np.ptp(v);ref['move'+str(s)]=r.side*(v[-1]-v[0]);ref['eff'+str(s)]=ref['move'+str(s)]/max(.05,np.abs(np.diff(v)).sum())
                if s==300:ref['scale']=np.median([np.ptp(v[h:h+61]) for h in (0,60,120,180,240)])
            mon=(pd.Timestamp(day)-pd.Timedelta(days=pd.Timestamp(day).weekday()+7)).date().isoformat()
            pub=birth[(birth.symbol==r.symbol)&(birth.published<=r.contact)&birth.day.between(mon,day)&birth.bank.eq('clock')].copy()
            pub['lip']=pub.bin*.5-.5*r.side;pub['dist']=r.side*(pub.lip-liq[-1]);pub=pub[(pub.bin*.5-r.center).abs()>1+1e-8]
            ahead=pub[pub.dist>=max(ref['spread'],.5)-1e-8].sort_values(['dist','published','source','kind'],ascending=[True,False,True,True])
            if len(ahead):
                h=ahead.iloc[0];ref.update(target=h.lip,distance=h.dist,target_days=pub.loc[pub.bin==h.bin,'day'].nunique())
                assert int(h.published)==r.published
            else: assert np.isnan(r.target) and r.published==-1
            for name,want in ref.items():
                err=abs(float(want)-float(getattr(r,name)));assert err<1e-8,(r.id,name,want,getattr(r,name))
                maxerr=max(maxerr,err);fields.append(name)
    result=dict(parent_order_rows=len(f),parent_pnl_equal=True,forecast_rows=len(fore),
        maturity_and_publication_violations=0,random_prefix_weeks=sorted(weeks),prefix_contacts=n,prefix_days=selected.day.nunique(),
        verified_prefix_fields=sorted(set(fields)),max_prefix_abs_error=maxerr)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__=='__main__':run()
