"""Compare source minute-boundary prices to causal spot book sides, including receipt timing."""
import numpy as np
import pandas as pd

from experiments.sixhour_lab.legacy_gc import upstream
from ..spot_minutes import CSV
from ..spot_native import DEST as NATIVE,materialize
from .market import DEST


MS=1_000_000
OUT=DEST/"ohlc_sides"


def quantiles(values):
    s=pd.Series(values,dtype=float).dropna()
    return dict(known=len(s),**{f"p{int(p*100):02d}":s.quantile(p) for p in (.05,.25,.5,.75,.90,.95,.99)},mean=s.mean())


def snapshot(ts,bid,ask,segment,clocks,strict=False):
    i=ts.searchsorted(clocks,"left" if strict else "right")-1
    safe=np.maximum(i,0)
    known=(i>=0)&(clocks<=ts[-1])&(clocks-ts[safe]<=15_000*MS)&(segment[safe]>=0)
    return safe,known,np.where(known,bid[safe],np.nan),np.where(known,ask[safe],np.nan)


def build():
    f=pd.read_parquet(DEST/"schedule.parquet").sort_values("available_ms").reset_index(drop=True)
    data=upstream()
    ix=np.searchsorted(data.time,f.available_ms)
    np.testing.assert_array_equal(data.time[ix],f.available_ms)
    clocks=f.available_ms.to_numpy()
    wanted=np.r_[clocks-60_000,clocks]
    needed=set(wanted.tolist())
    pieces=[]
    for p in pd.read_csv(CSV,usecols=["timestamp_ms","open","close"],chunksize=200_000):
        if p.timestamp_ms.iat[-1]<wanted.min():continue
        if p.timestamp_ms.iat[0]>wanted.max():break
        pieces.append(p[p.timestamp_ms.isin(needed)])
    marks=pd.concat(pieces).set_index("timestamp_ms",verify_integrity=True)
    f["previous_close"]=marks.close.reindex(clocks-60_000).to_numpy()
    f["next_open"]=marks.open.reindex(clocks).to_numpy()
    np.testing.assert_allclose(f.previous_close,data.close[ix],atol=1e-8,rtol=0,equal_nan=True)
    same=np.asarray(data.fill_time[ix])==clocks
    np.testing.assert_array_equal(np.isfinite(f.next_open),same)
    np.testing.assert_allclose(f.next_open.to_numpy()[same],data.fill[ix[same]],atol=1e-8,rtol=0)
    rows=[]
    for (week,day),part in f.groupby(["week","day"]):
        book,depth,_=materialize(NATIVE/week,day)
        _,ts,b,a,seg=book
        b=b/10.
        a=a/10.
        t=part.available_ms.to_numpy()*MS
        d=part[["day","week","available_ms","previous_close","next_open"]].copy()
        zero,at_known,zero_b,zero_a=snapshot(ts,b,a,seg,t)
        np.testing.assert_allclose(zero_b,part.decision_bid.to_numpy(),atol=1e-7,rtol=0,equal_nan=True)
        np.testing.assert_allclose(zero_a,part.decision_ask.to_numpy(),atol=1e-7,rtol=0,equal_nan=True)
        d["gc_symbol"]=part.gc_symbol
        gc=part.gc_route_known.eq(True)&part.gc_dec_seg.ge(0)
        d["gc_bid"]=part.gc_dec_bid.where(gc)
        d["gc_ask"]=part.gc_dec_ask.where(gc)
        d["known_at_T"]=at_known
        after=ts.searchsorted(t,"right")
        nxt=np.minimum(after,len(ts)-1)
        strictly_after=(after<len(ts))&(t>=ts[0])
        for label,delta,strict in (("before",0,True),("at",0,False),("ms100",100,False),("ms350",350,False)):
            i,known,bb,aa=snapshot(ts,b,a,seg,t+delta*MS,strict)
            if delta:
                # A changed epoch or invalid interruption cannot supply a continuous fill.
                known&=at_known&(seg[i]==seg[zero])
            bb=np.where(known,bb,np.nan);aa=np.where(known,aa,np.nan)
            d[label+"_bid"]=bb;d[label+"_ask"]=aa
            d[label+"_depth_bid"]=np.where(known,depth[i,0],np.nan)
            d[label+"_depth_ask"]=np.where(known,depth[i,1],np.nan)
            d[label+"_age_ms"]=np.where(known,(t+delta*MS-ts[i])/MS,np.nan)
            if delta:
                d[label+"_new_record"]=pd.array([bool(v) if k else None for v,k in zip(ts[i]>t,known)],dtype="boolean")
                d[label+"_bbo_changed"]=pd.array([bool(v) if k else None for v,k in zip(
                    (np.abs(bb-zero_b)>1e-7)|(np.abs(aa-zero_a)>1e-7),known)],dtype="boolean")
        good_next=at_known&strictly_after&(seg[nxt]==seg[zero])&((ts[nxt]-t)<=15_000*MS)
        d["next_record_ms"]=np.where(strictly_after,(ts[nxt]-t)/MS,np.nan)
        d["bracket_wait_ms"]=np.where(good_next,(ts[nxt]-t)/MS,np.nan)
        d["bracket_gap_ms"]=np.where(good_next,(ts[nxt]-ts[zero])/MS,np.nan)
        d["first_after_bid"]=np.where(good_next,b[nxt],np.nan);d["first_after_ask"]=np.where(good_next,a[nxt],np.nan)
        for label,changed in (("first_bid_change",np.abs(np.diff(b))>1e-7),
                              ("first_bbo_change",(np.abs(np.diff(b))>1e-7)|(np.abs(np.diff(a))>1e-7))):
            events=np.flatnonzero(changed)+1
            if not len(events):
                d[label+"_bid"]=np.nan;d[label+"_ask"]=np.nan;d[label+"_wait_ms"]=np.nan
                continue
            pos=ts[events].searchsorted(t,"right")
            loc=events[np.minimum(pos,len(events)-1)]
            ok=at_known&(pos<len(events))&(seg[loc]==seg[zero])&(ts[loc]-t<=15_000*MS)
            d[label+"_bid"]=np.where(ok,b[loc],np.nan);d[label+"_ask"]=np.where(ok,a[loc],np.nan)
            d[label+"_wait_ms"]=np.where(ok,(ts[loc]-t)/MS,np.nan)
        rows.append(d)
    out=pd.concat(rows,ignore_index=True)
    out.to_parquet(OUT/"clocks.parquet",index=False,compression="zstd")
    return out


def summarize(d):
    prices=[];timing=[];spread=[]
    for label,g in [("all",d),*list(d.groupby("week"))]:
        for post in ("before","at","ms100","ms350","first_after","first_bbo_change","first_bid_change","gc"):
            b=g[post+"_bid"];a=g[post+"_ask"];mid=(a+b)/2
            for field in ("previous_close","next_open"):
                z=g[field]
                for side,mark in (("bid",b),("mid",mid),("ask",a)):
                    error=(z-mark).dropna()
                    prices.append(dict(week=label,snapshot=post,source=field,side=side,clocks=len(g),
                        signed_mean=error.mean(),signed_median=error.median(),same_cent=error.abs().le(.0050001).mean(),
                        exact=error.abs().le(1e-7).mean(),within_cent=error.abs().le(.0100001).mean(),
                        **quantiles(error.abs())))
        for col in ("before_age_ms","at_age_ms","ms100_age_ms","ms350_age_ms","bracket_wait_ms","bracket_gap_ms",
                    "first_bid_change_wait_ms","first_bbo_change_wait_ms",
                    "next_record_ms","ms100_new_record","ms350_new_record","ms100_bbo_changed","ms350_bbo_changed"):
            timing.append(dict(week=label,metric=col,clocks=len(g),**quantiles(g[col].dropna().astype(float))))
        free=g.dropna(subset=["gc_ask","at_ask","gc_bid","at_bid"]).copy()
        gap=(free.gc_bid+free.gc_ask-free.at_bid-free.at_ask)/2
        for metric,value in (("gc_minus_spot_mid",gap),("change_in_gc_spot_basis_3m",gap.diff().where(free.available_ms.diff().eq(180000))),
                             ("gc_top_spread",free.gc_ask-free.gc_bid),("spot_top_spread",free.at_ask-free.at_bid),
                             ("spot_1oz_spread",free.at_depth_ask-free.at_depth_bid),
                             ("spot_1oz_spread_plus_025",free.at_depth_ask-free.at_depth_bid+.25),
                             ("gc_covers_spot_spread",(free.gc_ask-free.gc_bid+1e-8>=free.at_ask-free.at_bid).astype(float)),
                             ("gc_covers_spot_spread_plus_025",(free.gc_ask-free.gc_bid+1e-8>=free.at_ask-free.at_bid+.25).astype(float)),
                             ("preclose_minus_open",g.previous_close-g.next_open)):
            spread.append(dict(week=label,metric=metric,**quantiles(value)))
        true_move=(free.gc_bid+free.gc_ask).diff()/2
        spot_move=(free.at_bid+free.at_ask).diff()/2
        valid=free.available_ms.diff().eq(180000)
        atrace=(true_move-spot_move).abs().where(valid)
        spread.append(dict(week=label,metric="absolute_3m_midpoint_change_difference",pearson=true_move[valid].corr(spot_move[valid]),
            **quantiles(atrace)))
    pd.DataFrame(prices).to_csv(OUT/"price_errors.csv",index=False)
    pd.DataFrame(timing).to_csv(OUT/"receipt_timing.csv",index=False)
    pd.DataFrame(spread).to_csv(OUT/"gc_spot.csv",index=False)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    summarize(build())
