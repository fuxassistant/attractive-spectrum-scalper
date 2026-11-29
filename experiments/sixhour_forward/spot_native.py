"""Physical landmarks and 1-oz depth-marked accounts from the XAUUSD DOM archives."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from numba import njit

from experiments.landmark_level_routes.calendar import market_clocks
from experiments.landmark_level_routes.paths import NS,LAT,index_at
from experiments.landmark_regimes.native import observe
from experiments.poi_return_trend.events import one_day
from experiments.poi_reversal_cost.replay import detect
from experiments.poi_reversal_cost.report import account
from experiments.adaptive_poi_route.learn import daily_results
from .evaluate import forecast,totals,weeks
from .source import OUT
from .spot_recover import DEST


@lru_cache(maxsize=4)
def first_cross_by_epoch(week):
    rows=pd.read_parquet(week/"quotes.parquet",columns=["event_ns","epoch","recovered_crossed"],
                         filters=[("recovered_crossed","=",1)])
    return rows.groupby("epoch").event_ns.min().to_dict()


def materialize(week,day,quarantine=False):
    epoch=pd.Timestamp(day,tz="UTC").value
    f=pd.read_parquet(week/"quotes.parquet",filters=[("event_ns",">=",epoch),("event_ns","<",epoch+86400*NS)])
    if len(f)<2:return None
    if f.event_ns.duplicated().any():
        # The receiver may publish two packets at one wall time or regress. A shared timestamp
        # is usable only if every packet is usable and belongs to the same connection.
        known=f.groupby("event_ns",sort=False).quote_known.min()
        epochs=f.groupby("event_ns",sort=False).epoch.nunique()
        f=f.drop_duplicates("event_ns",keep="last").copy()
        f["quote_known"]=f.event_ns.map(known).eq(1)&f.event_ns.map(epochs).eq(1)
    t,bids,asks,ep=(f[c].to_numpy() for c in ("event_ns","bid_scaled","ask_scaled","epoch"))
    good=f.quote_known.to_numpy().astype(bool)&(bids>0)&(asks>bids)&(f.balance_error.to_numpy()==0)
    if quarantine:
        for epoch,first in first_cross_by_epoch(week).items():
            good &= (ep!=epoch)|(t<first)
    reset=np.r_[True,(np.diff(t)>15*NS)|(np.diff(ep)!=0)|(good[1:]!=good[:-1])]
    seg=np.where(good,reset.cumsum(),-1).astype(np.int32)
    # Numeric adapter to historical geometry. One unit is 0.1 USD. Decimal spot prices stay unrounded.
    bid=bids/1e4
    exact_two_price=(bids+asks)/1e4
    ask=exact_two_price-bid
    assert np.array_equal(bid+ask,exact_two_price)
    book=(t,t,bid,ask,seg)
    walk_b=f.bid_vwap_1oz_scaled.to_numpy()/1e5
    walk_a=f.ask_vwap_1oz_scaled.to_numpy()/1e5
    assert (np.diff(t)>0).all()
    verified=np.isfinite(walk_b)&np.isfinite(walk_a)&good
    assert (walk_b[verified]<=bids[verified]/1e5+1e-8).all()
    assert (walk_a[verified]>=asks[verified]/1e5-1e-8).all()
    hours_good=np.flatnonzero(good)
    first=int(t[hours_good[0]]) if len(hours_good) else -1
    last=int(t[hours_good[-1]]) if len(hours_good) else -1
    facts=dict(day=str(day),week=week.name,groups=len(t),known=good.sum(),walk_known=verified.sum(),
               first_known=first,last_known=last,london_good=bool(index_at(*[book[i] for i in (0,1,4)],
                   pd.Timestamp(day+" 08:00",tz="Europe/London").value)>=0),
               p50_spread=np.median((asks[good]-bids[good])/1e5) if hours_good.size else np.nan)
    return book,np.column_stack([walk_b,walk_a]),facts


def birthmarks(day,book):
    raw,t,b,a,seg=book
    origin=pd.Timestamp(day,tz="UTC").value
    result=[]
    for clock,name in market_clocks(day):
        for bank,start in (("clock",clock),("shift",clock-20*60*NS)):
            end=start+5*60*NS
            if start<origin:continue
            # Reuse the original prefix coverage admission; geometry is measured in exact spot coordinates.
            coverage=observe(book,start,end,start==origin)
            if not coverage["supported"]:continue
            i=t.searchsorted(start,"left")-1
            j=t.searchsorted(end,"left")
            if coverage["reset_start"]:i=max(0,i+1)+np.flatnonzero(seg[max(0,i+1):j]>=0)[0]
            bins=np.floor((a[i:j]+b[i:j]+5+1e-8)/10.).astype(np.int64)
            spans=np.diff(np.r_[np.maximum(t[i:j],start),end])
            low=bins.min();dwell=np.bincount(bins-low,weights=spans).argmax()+low
            for kind,cell in (("high",bins.max()),("low",low),("dwell",dwell)):
                result.append(dict(day=day,symbol="XAUUSD",bank=bank,source=name,kind=kind,bin=int(cell),
                                   observed_end=end,published=clock+5*60*NS))
    return result


@njit
def native_exit(data,walk,stamp,deadline,side,center,cap):
    raw,t,b,a,seg=data
    i=index_at(raw,t,seg,stamp)
    j=index_at(raw,t,seg,stamp+LAT)
    if min(i,j)<0 or seg[i]!=seg[j]:
        return np.nan,-1,-1
    paid=walk[j,1 if side==1 else 0]
    if not np.isfinite(paid):return np.nan,-1,-1
    trigger=deadline;status=0
    for k in range(i,np.searchsorted(t,deadline)):
        if seg[i]!=seg[k]:return np.nan,-1,-1
        gain=side*(walk[k,0 if side==1 else 1]-paid)
        if k>=j and not np.isfinite(gain):return np.nan,-1,-1
        if k>=j and gain<=-cap+1e-8:
            trigger=max(t[k],stamp+LAT);status=2;break
        if abs((b[k]+a[k])/20.-center)<=.5+1e-8:
            trigger=max(t[k],stamp+LAT);status=1;break
    end=trigger+LAT
    ex=index_at(raw,t,seg,end)
    if ex<j or seg[ex]!=seg[j]:return np.nan,-1,-1
    payout=side*(walk[ex,0 if side==1 else 1]-paid)
    if not np.isfinite(payout):return np.nan,-1,-1
    return payout,end,status


def run(quarantine=False):
    receipts=sorted(DEST.glob("*/receipt.json"))
    assert len(receipts)==4,"Incomplete native source preparation"
    data_days={}
    coverage=[]; all_births=[]
    for path in receipts:
        receipt=json.loads(path.read_text())
        for clock in pd.bdate_range(receipt["start"],periods=5):
            day=str(clock.date())
            week=path.parent
            item=materialize(week,day,quarantine)
            if item is None:continue
            book,_,facts=item
            coverage.append(facts)
            if facts["known"]>0:
                data_days[day]=week
                all_births.extend(birthmarks(day,book))
    births=pd.DataFrame(all_births)
    coverage=pd.DataFrame(coverage)
    fol=OUT/"spot"/("dom_strict" if quarantine else "dom_study");fol.mkdir(parents=True,exist_ok=True)
    all_rows=[];all_deals=[];origins=[]
    for day,week in sorted(data_days.items()):
        book,walk,_=materialize(week,day,quarantine)
        src=dict(symbol="XAUUSD",selection_available_ns=pd.Timestamp(day+" 08:00",tz="Europe/London").value)
        raw,t,b,a,seg=book;mid=(a+b)/20.
        events,_,slots=one_day(day,src,births,book)
        origins.extend(slots)
        pmon=pd.Timestamp(day)-pd.offsets.Week(weekday=0)
        if pd.Timestamp(day).weekday()>0:pmon-=pd.Timedelta(days=7)
        has_prior_week=all(str(d.date()) in data_days for d in pd.bdate_range(pmon,periods=5))
        for r in events:
            depart=r["depart_ns"]
            if depart<0:continue
            i=index_at(raw,t,seg,depart);end=t.searchsorted(r["deadline_ns"],"left")
            out=r["depart_side"]*(mid[i:end]-r["center"])
            ix,peaks,elapsed,eff=detect(t[i:end],out,seg[i:end],0,len(out),depart,4.)
            if ix[2]<0:continue
            k=i+ix[2];stamp=max(depart,t[k]);side=-r["depart_side"]
            if stamp+LAT>=r["deadline_ns"]:continue
            status=r["return_status"];eid=r["event_id"]
            all_rows.append(dict(id=eid,day=day,bank=r["bank"],clock=r["clock"],kind=r["kind"],center=r["center"],
                                 signal=stamp,side=side,remain=side*(r["center"]-mid[k])-.5,
                                 minutes=(r["deadline_ns"]-stamp)/(60*NS),peak=peaks[2],seconds=elapsed[2],eff=eff[2],
                                 history_previous_week_available=has_prior_week,mid=mid[k],spread=(a[k]-b[k])/10.,
                                 returns=1. if status=="RETURN" else 0. if status=="NO_RETURN" else np.nan))
            for cap in (4.,np.inf):
                cash,end_ns,outcome=native_exit(book,walk,stamp,r["deadline_ns"],side,r["center"],cap)
                all_deals.append(dict(id=eid,cap=cap,pnl=cash,end=end_ns,exit_status=outcome))
    x,limits,_=forecast(pd.DataFrame(all_rows))
    for freq,cut in limits["geometry"].items():x[freq]=x.geometry>=cut
    x["all"]=True
    dates=sorted({s["day"] for s in origins if s["origin_supported"]})
    f=x.merge(pd.DataFrame(all_deals),on="id",validate="one_to_many")
    stats=[];weeks_rows=[];days_rows=[]
    for (bank,cap),g in f.groupby(["bank","cap"]):
        for plan in ("all","wide","strict"):
            selected=g[g[plan]]
            for fee in (0.,.25,.50):
                p=selected.assign(pnl=selected.pnl-fee)
                ledger=account(p)
                d=daily_results(ledger,dates);w=weeks(d)
                meta=dict(bank=bank,cap=cap,policy=plan,fee_per_roundtrip=fee)
                stats.append(dict(**meta,admitted=len(p),physical_known=p.returns.count(),physical_rate=p.returns.mean(),
                                  median_spread=p.spread.median(),**totals(d,w,ledger)))
                weeks_rows.append(w.reset_index().assign(**meta))
                days_rows.append(d.reset_index().assign(**meta))
    for table,name in ((coverage,"market_coverage"),(births,"births"),(x,"signals"),(f,"orders"),(pd.DataFrame(origins),"slots")):
        table.to_parquet(fol/(name+".parquet"),index=False,compression="zstd")
    pd.DataFrame(stats).to_csv(fol/"accounts.csv",index=False)
    pd.concat(weeks_rows).to_csv(fol/"weekly.csv",index=False)
    pd.concat(days_rows).to_csv(fol/"daily.csv",index=False)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--quarantine-crossed-epoch",action="store_true")
    run(parser.parse_args().quarantine_crossed_epoch)
