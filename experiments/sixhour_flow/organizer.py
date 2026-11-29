"""A causal, more frequent Renko sampling clock and a portable measured-effort context."""
import argparse
from hashlib import blake2b
import json

import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.build import catalog
from experiments.poi_route_risk.prepare import clock
from experiments.small_take_player.inputs import book
from .event_execution import pay
from .features import OUT,FORWARD,NS,trades_source
from .features import market_folder as folder

DEST=OUT/"events"
LATS=(0,100,350)


def eligible_times(s,br,day,selection):
    t=s.t.to_numpy()
    b=br.t.to_numpy()
    i=t.searchsorted(b,"right")-1
    start=max(selection,clock(day,"08:00","Europe/London"))
    end=clock(day,"15:30","America/New_York")
    allowed=(b>=start)&(b<end)&(i>=960)&s.entry.to_numpy()[i]
    seg=s.seg.to_numpy()
    allowed&=(seg[i]==seg[np.maximum(0,i-960)])&(seg[i]>=0)&(br.seg.to_numpy()==seg[i])
    previous=-1
    selected=[]
    for k in np.flatnonzero(allowed):
        if b[k]>=previous+120*NS:
            selected.append(k)
            previous=b[k]
    return np.array(selected,dtype="int64")


def mode_price(prices,weights):
    bins=np.floor(prices*2+.5).astype("int64")
    low=bins.min()
    counts=np.bincount(bins-low,weights=weights)
    top=int(counts.argmax())
    return (top+low)/2,counts[top]/counts.sum(),(np.flatnonzero(counts)+low)/2


def location(current,orientation,center,history,short):
    hist=np.abs(history-center)<=.5+1e-9
    now=np.abs(short-center)<=.5+1e-9
    return dict(offset=(current-center)*orientation,dist=abs(current-center),
                dwell=hist.mean(),visits=int(hist[0])+np.count_nonzero(hist[1:]&~hist[:-1]),
                dwell_now=now.mean(),approach=abs(short[0]-center)-abs(current-center))


def compress(q):
    raw=q.available_ns.to_numpy()
    bb=q.bid_nano.to_numpy()
    aa=q.ask_nano.to_numpy()
    good=q.valid.to_numpy()&(bb>0)&(aa>bb)&(q.bid_size.to_numpy()>0)&(q.ask_size.to_numpy()>0)
    ep=q.epoch.to_numpy()
    reset=np.r_[True,(np.diff(raw)>15*NS)|(ep[1:]!=ep[:-1])|(good[1:]!=good[:-1])]
    segments=np.where(good,reset.cumsum(),-1).astype("int32")
    keep=reset|np.r_[reset[1:],True]|np.r_[True,(np.diff(bb)!=0)|(np.diff(aa)!=0)|(raw[1:]//NS!=raw[:-1]//NS)]
    return (raw,raw[keep],bb[keep]/NS,aa[keep]/NS,segments[keep]),good


def book_state(q,raw,now,side):
    # As-of snapshots at decision and at one-second historical boundaries.
    ticks=np.arange(61,dtype="int64")
    ix=raw.searchsorted(now-ticks*NS,"right")-1
    b=q.bid_size.to_numpy()[ix].astype(float);a=q.ask_size.to_numpy()[ix].astype(float)
    imbalance=(b-a)/np.maximum(1.,a+b)*side
    depth=np.log1p(a+b)
    return dict(book_now=imbalance[0],book10=imbalance[:10].mean(),book60=imbalance.mean(),
                book_change=imbalance[:5].mean()-imbalance[10:30].mean(),
                log_depth=depth[0],depth_change=depth[:5].mean()-depth[10:30].mean(),
                updates5=(raw.searchsorted(now,"right")-raw.searchsorted(now-5*NS,"right"))/5)


def features(day,k,j,br,s,sec,price,sp,tr,now,current,side):
    bt,di,batch,bseg=br
    st,p,v,ag=tr
    end=sec.searchsorted(now-60*NS,"right")
    start=sec.searchsorted(now-960*NS,"right")
    history=price[start:end]
    short=price[j-30:j+1]
    dwell,share,support=mode_price(history,None)
    a,e=st.searchsorted([now-960*NS,now-60*NS],"right")
    if e>a:
        volume,vshare,_=mode_price(p[a:e],v[a:e])
    else:
        volume,vshare=np.nan,np.nan
    seed=int.from_bytes(blake2b(f"{day}/{now}".encode(),digest_size=8).digest(),"big")
    pseudo=support[seed%len(support)]
    # Five complete ordinary calendar minutes, including the last one before decision.
    completed=((now//(60*NS))*(60*NS))
    u=sec.searchsorted(completed,"left")
    ranges=[np.ptp(price[u-60*x:u-60*(x-1)]) for x in range(1,6)]
    unit=max(1.,float(np.median(ranges)))
    i=max(0,k-32,bt.searchsorted(now-960*NS,"right"))
    i=max(i,k-np.count_nonzero(bseg[i:k]==bseg[k]))
    dirs=di[i:k+1]
    reverse=np.flatnonzero(dirs!=side)
    run=len(dirs)-1-reverse[-1] if len(reverse) else len(dirs)
    early=(now-clock(day,"08:00","Europe/London"))/NS/3600
    hny=pd.Timestamp(now,unit="ns",tz="UTC").tz_convert("America/New_York")
    x=dict(unit=unit,history_rises=run,side=side,turn=int(len(dirs)>1 and dirs[-2]!=side),
           early=early,nyhour=hny.hour+hny.minute/60,spread=sp[j],spread_now=abs(s["ask"]-s["bid"]),
           batch=batch[k],last_age=(now-bt[k-1])/NS if k>i else np.nan,
           tempo=(now-bt[max(i,k-7)])/NS/max(1,k-max(i,k-7)),
           last8=np.average(di[max(i,k-7):k+1],weights=batch[max(i,k-7):k+1])*side,
           range15=np.ptp(history),dwell_share=share,vol_share=vshare,
           vw_gap=side*(current-s["vw300"]),vw_sig=s["sd300"],vw_lon=side*(current-s["vwlon"]))
    for name,center in (("dwell",dwell),("volume",volume),("null",pseudo)):
        if np.isfinite(center):
            x.update({name+"_"+key:v for key,v in location(current,side,center,history,short).items()})
        x[name+"_center"]=center
    for w in (15,60,300):
        a,e=st.searchsorted([now-w*NS,now],"right")
        vwin=v[a:e]; qty=vwin.sum()
        seq=np.r_[price[j-w+1:j+1],current]
        delta=np.diff(seq); nonzero=delta[np.abs(delta)>1e-9]
        net=side*(current-seq[0]); travel=np.abs(delta).sum()
        nbrick=k+1-bt.searchsorted(now-w*NS,"right")
        qw=sp[j-w+1:j+1]
        measure=dict(contracts=np.log1p(qty),prints=np.log1p(e-a),net=net,range=np.ptp(seq),
                     efficiency=net/max(.1,travel),flips=np.count_nonzero(nonzero[1:]*nonzero[:-1]<0),
                     impact=net/np.sqrt(max(1.,qty)),activity=np.log1p(qty/max(1,nbrick)),pace=nbrick,
                     spread_mean=qw.mean(),spread_churn=np.mean(np.abs(np.diff(qw))>1e-8),
                     gap_to_print=side*(current-np.average(p[a:e],weights=vwin)) if qty else np.nan,
                     signed=np.sum(vwin*ag[a:e])*side/qty if qty else np.nan)
        x.update({f"w{w}_{key}":value for key,value in measure.items()})
    return x


def day_data(day,src,*,dest=None,market_folder=None,trade=None):
    dest=DEST/(day+".parquet") if dest is None else dest
    if dest.exists(): return None
    d=folder(day) if market_folder is None else market_folder
    trade=trades_source(day) if trade is None else trade
    if not trade.exists() or not (d/"bricks.parquet").exists(): return "missing"
    secdata=pd.read_parquet(d/"seconds.parquet")
    br=pd.read_parquet(d/"bricks.parquet").query("sc==100").reset_index(drop=True)
    chosen=eligible_times(secdata,br,day,int(src["selection_available_ns"]))
    q=book(day)
    data,good=compress(q)
    raw,t,b,a,seg=data
    trades=pd.read_parquet(trade)
    signed=trades.side.map({65:-1.,66:1.,78:0.}).fillna(0.).to_numpy() if "side" in trades else np.full(len(trades),np.nan)
    tr=trades.ts_recv.to_numpy(),trades.price.to_numpy(),trades["size"].to_numpy(),signed
    sec=secdata.t.to_numpy()
    mid=(secdata.bid.to_numpy()+secdata.ask.to_numpy())/2
    spread=secdata.ask.to_numpy()-secdata.bid.to_numpy()
    bt,di,batch,bseg=(br[n].to_numpy() for n in ("t","di","batch","seg"))
    recs=[]
    for k in chosen:
        now=bt[k]
        raw_i=raw.searchsorted(now,"right")-1
        if raw[raw_i]!=now or not good[raw_i]:
            continue
        j=sec.searchsorted(now,"right")-1
        ix=t.searchsorted(now,"right")-1
        old=t.searchsorted(now-960*NS,"right")-1
        if old<0 or seg[old]!=seg[ix] or seg[ix]<0:
            continue
        side=int(di[k])
        current=(a[ix]+b[ix])/2
        s={n:secdata[n].iat[j] for n in ("vw300","vwlon","sd300")}
        s.update(bid=b[ix],ask=a[ix])
        x=features(day,k,j,(bt,di,batch,bseg),s,sec,mid,spread,tr,now,current,side)
        x.update(book_state(q,raw,now,side))
        x.update(date=day,decision_ns=now,uid=f"event/{now}",symbol=src["symbol"],mid=current,
                 bid=b[ix],ask=a[ix])
        deadline=now+1800*NS
        if k+12<len(bt) and bseg[k+12]==bseg[k]:
            deadline=min(deadline,bt[k+12])
        for ms in LATS:
            for rel,sign in (("with",side),("against",-side)):
                for strategy,runner in (("fixed",False),("runner",True)):
                    result=pay(*data,now,sign,deadline,x["unit"],ms*NS//1000,runner)
                    prefix=f"y_{rel}_{strategy}_{ms}_"
                    for n,val in zip(("cash","end","status","mfe","mae"),result):
                        x[prefix+n]=val
        x.update(y_deadline=deadline,maturity=now+1801*NS)
        recs.append(x)
    pd.DataFrame(recs).to_parquet(dest,index=False,compression="zstd")
    return len(recs)


def run(days):
    DEST.mkdir(exist_ok=True,parents=True)
    registry=catalog()
    later=json.loads((FORWARD/"inputs"/"contract_census.json").read_text())
    assert all(r["matches_cache"] for r in later)
    registry.update({r["date"]:r for r in later})
    for i,d in enumerate(days or sorted(registry)):
        n=day_data(d,registry[d])
        if (i+1)%10==0 or n=="missing" or days:
            print(i+1,d,n,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--days",nargs="*")
    run(p.parse_args().days)
