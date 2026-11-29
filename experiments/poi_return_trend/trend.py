"""Causal GC moving averages at the actual observation, touch, departure and return.

All prices are USD/oz on the selected contract. Positive signed quantities here
mean an upward move; orientation belongs to the downstream decision. A 20m VWAP
uses all accepted native T prints received in (T-20m,T]. SMA20 uses twenty
completed UTC-minute closes, each measured at the prevailing supported midpoint.
"""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.small_take_player.inputs import HISTORY, PRINTS, RESULTS


SECOND = 10**9
MINUTE = 60*SECOND
OUT = RESULTS / "poi_return_trend"
STAGES = ("origin","touch","depart","return")


def averages(raw, clock, mid, segment, trades, day_start, stamps):
    stamps = np.asarray(stamps, dtype=np.int64)
    ts = trades.ts_recv.to_numpy(np.int64)
    price = trades.price.to_numpy(float)
    size = trades["size"].to_numpy(float)
    if np.any(np.diff(ts)<0) or np.any(size<=0) or not np.isfinite(price).all():
        raise ValueError("Invalid native print tape")
    benchmark = price[0] if len(price) else 0.
    qty = np.r_[0., np.cumsum(size)]
    turn = np.r_[0., np.cumsum((price-benchmark)*size)]

    def quote_info(moment):
        i = clock.searchsorted(moment, side="right")-1
        j = raw.searchsorted(moment, side="right")-1
        valid = (i>=0)&(j>=0)&(moment-raw[j]<=15*SECOND)&(segment[i]>=0)
        return i, np.where(valid,segment[i],-1)

    def lines(moment):
        i, seg = quote_info(moment)
        valid = seg>=0
        idx = ts.searchsorted(moment, side="right")
        left = ts.searchsorted(moment-20*MINUTE, side="right")
        supported = valid & (seg == quote_info(moment-20*MINUTE)[1])
        volume = qty[idx]-qty[left]
        rolled = np.divide(turn[idx]-turn[left],volume,out=np.full(len(idx),np.nan),
                           where=supported & (volume>0)) + benchmark
        utc0 = ts.searchsorted(day_start)
        first = int(clock.searchsorted(day_start))
        early_end = int(clock.searchsorted(day_start+15*SECOND,side="right"))
        good_early=np.flatnonzero(segment[first:early_end]>=0)
        from_open = np.zeros(len(idx),dtype=bool)
        if len(good_early):
            first+=int(good_early[0])
            from_open = valid & (moment>=clock[first]) & (seg==segment[first])
        session_size = qty[idx]-qty[utc0]
        utc = np.divide(turn[idx]-turn[utc0],session_size,out=np.full(len(idx),np.nan),
                        where=from_open & (session_size>0)) + benchmark
        bar_end = moment//MINUTE*MINUTE
        closes = bar_end[:,None] - np.arange(19,-1,-1)*MINUTE - 1
        close_idx, close_segments = quote_info(closes)
        sma = np.where(valid & np.all(close_segments==seg[:,None],axis=1),
                       mid[close_idx].mean(axis=1),np.nan)
        return {"sma20":sma,"vwap20":rolled,"vwap_utc":utc},np.where(supported,volume,np.nan)

    i, seg = quote_info(stamps)
    result={"mid":np.where(seg>=0, mid[i], np.nan)}
    current, result["volume20"] = lines(stamps)
    previous, _ = lines(stamps-5*MINUTE)
    for key in current:
        result[key] = current[key]
        result[key+"_gap_usd"] = result["mid"] - current[key]
        result[key+"_slope5_usd"] = current[key]-previous[key]
    for minutes in (1,5):
        idx, past_seg = quote_info(stamps-minutes*MINUTE)
        result[f"move{minutes}_usd"] = np.where((seg>=0)&(seg==past_seg), mid[i]-mid[idx], np.nan)
    # Stationary one-second sampling avoids dependence on message intensity.
    sample_time = stamps[:,None] - np.arange(300,-1,-1)*SECOND
    sample_i, _ = quote_info(sample_time)
    sampled = mid[sample_i]
    complete = np.isfinite(result["move5_usd"])
    path = np.abs(np.diff(sampled,axis=1)).sum(axis=1)
    result["range5_usd"] = np.where(complete,np.ptp(sampled,axis=1),np.nan)
    result["eff5"] = np.divide(abs(result["move5_usd"]),path,out=np.full(len(stamps),np.nan),
                               where=complete & (path>0))
    return pd.DataFrame(result,index=pd.Index(stamps,name="ns"))


@lru_cache(maxsize=1)
def manifest():
    records = json.loads((PRINTS/"trades_manifest.json").read_text())["days"]
    return {(x["date"],x["symbol"]):x for x in records}


def source(day,symbol):
    daybook = HISTORY[day]
    rec = manifest().get((day,symbol))
    if symbol!=daybook["symbol"] or (rec is not None and rec["capture"] != daybook["key"]):
        raise ValueError(f"Trade/quote contract mismatch: {day} {symbol}")
    raw,t,b,a,seg=tape(day)
    if rec is None:
        empty=pd.DataFrame(columns=["ts_recv","size","price"],dtype=float)
        return raw,t,(b+a)*.05,seg,empty
    path=PRINTS/f"{day}.parquet"
    with path.open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest()!=rec["file"]["sha256"]:
            raise ValueError(f"Trade tape checksum mismatch: {day}")
    trades=pd.read_parquet(path,columns=["ts_recv","size","price"])
    if len(trades)!=rec["trades"] or trades["size"].sum()!=rec["volume"]:
        raise ValueError("Trade count/volume mismatch")
    return raw,t,(b+a)*.05,seg,trades


def at_times(day, symbol, stamps):
    data = source(day,symbol)
    stamps=np.asarray(stamps,dtype="int64")
    chunks=np.array_split(stamps,max(1,(len(stamps)+999)//1000))
    result=pd.concat([averages(*data,pd.Timestamp(day,tz="UTC").value,chunk) for chunk in chunks])
    available=(day,symbol) in manifest()
    result["prints_available"]=int(available)
    if not available:
        result["volume20"]=np.nan
    return result


def enrich_day(group):
    if group.symbol.nunique()!=1:
        raise ValueError("Mixed contracts inside archive date")
    s = group[[stage+"_ns" for stage in STAGES]].fillna(-1).to_numpy(np.int64)
    times = np.unique(s)
    clocks = at_times(group.day.iloc[0],group.symbol.iloc[0],times)
    out=[group.reset_index(drop=True)]
    for j,stage in enumerate(STAGES):
        z=clocks.loc[s[:,j]].reset_index(drop=True).add_prefix(stage+"_")
        z.loc[s[:,j]<0,:]=np.nan
        for common in z.columns.intersection(group.columns):
            np.testing.assert_allclose(z[common],group[common],atol=1e-8,rtol=0,equal_nan=True)
            z=z.drop(columns=common)
        out.append(z)
    return pd.concat(out,axis=1)


def audit(enriched,out):
    # Direct prefix reconstructions use scalar independent SMA and VWAP calculations.
    active=enriched[enriched.bank=="clock"].copy()
    active["week"]=pd.to_datetime(active.day).dt.to_period("W").astype(str)
    rng=np.random.default_rng(20261129)
    checks=[]
    n_weeks=min(4,active.week.nunique())
    for week,stage in zip(rng.choice(sorted(active.week.unique()),n_weeks,replace=False),STAGES):
        pool=active[active.week.eq(week)&active[stage+"_vwap20"].notna()&
                    active[stage+"_sma20"].notna()]
        if pool.empty:
            continue
        row=pool.iloc[rng.integers(len(pool))]
        now=int(row[stage+"_ns"])
        raw,t,mid,seg,tr=source(row.day,row.symbol)
        k=raw.searchsorted(now,"right")
        m=t.searchsorted(now,"right")
        sub=tr[tr.ts_recv<=now]
        at=averages(raw[:k],t[:m],mid[:m],seg[:m],sub,pd.Timestamp(row.day,tz="UTC").value,
                    np.array([now],dtype="int64")).iloc[0]
        model_values=np.array([row[stage+"_"+k] for k in at.index],dtype=float)
        np.testing.assert_allclose(model_values,at.to_numpy(float),atol=1e-8,rtol=0,equal_nan=True)
        print_window=sub[sub.ts_recv>now-20*MINUTE]
        exact=np.average(print_window.price,weights=print_window["size"])
        utc_error=np.nan
        if np.isfinite(at.vwap_utc):
            utc_window=sub[sub.ts_recv>=pd.Timestamp(row.day,tz="UTC").value]
            utc_direct=np.average(utc_window.price,weights=utc_window["size"])
            np.testing.assert_allclose(utc_direct,at.vwap_utc,atol=1e-8,rtol=0)
            utc_error=abs(utc_direct-at.vwap_utc)
        boundary=now//MINUTE*MINUTE
        closes=[mid[t.searchsorted(boundary-n*MINUTE,"left")-1] for n in range(20)]
        np.testing.assert_allclose([exact,np.mean(closes)],[at.vwap20,at.sma20],atol=1e-8,rtol=0)
        checks.append(dict(event_id=row.event_id,day=row.day,stage=stage,ns=now,
                           exact_trade_count=len(print_window),exact_volume=int(print_window["size"].sum()),
                           max_vwap_error=abs(exact-at.vwap20),utc_vwap_error=utc_error,prefix_fields=len(at)))
    pd.DataFrame(checks).to_csv(out/"trend_prefix_check.csv",index=False)
    summary=[]
    for (part,bank),g in enriched.groupby(["split","bank"]):
        for stage in STAGES:
            visible=g[g[stage+"_ns"]>=0]
            summary.append(dict(split=part,bank=bank,stage=stage,rows=len(visible),
                trade_missing=int(visible[stage+"_prints_available"].eq(0).sum()),
                sma20=visible[stage+"_sma20"].count(),vwap20=visible[stage+"_vwap20"].count(),
                vwap_utc=visible[stage+"_vwap_utc"].count(),
                aligned_lines=(np.sign(visible[stage+"_sma20_slope5_usd"])==
                               np.sign(visible[stage+"_vwap20_slope5_usd"])).sum(),
                paired_slopes=visible[[stage+"_vwap20_slope5_usd",stage+"_sma20_slope5_usd"]].dropna().shape[0]))
    pd.DataFrame(summary).to_csv(out/"trend_coverage.csv",index=False)


def price_near_level(enriched,out):
    """Describe whether a published level coincides with either moving line at decision time."""
    tasks=(("origin","approach_status","TOUCH","MISS"),("touch","depart_status","PASS","BOUNCE"),
           ("depart","return_status","RETURN","NO_RETURN"),("return","hold_status","HOLD","FAIL"))
    records=[]
    for stage,label,yes,no in tasks:
        eligible=enriched[enriched[stage+"_ns"]>=0].copy()
        vw=eligible[stage+"_vwap20"]
        ma=eligible[stage+"_sma20"]
        close_vw=(vw-eligible.center).abs()<=.5+1e-9
        close_ma=(ma-eligible.center).abs()<=.5+1e-9
        eligible["lines_inside_zone"]=np.select(
            [ma.isna()|vw.isna(),close_vw&close_ma,close_vw,close_ma],
            ["UNKNOWN","both","vwap_only","sma_only"], default="neither")
        for (part,bank,which),g in eligible.groupby(["split","bank","lines_inside_zone"]):
            y=g[label].map({yes:1.,no:0.})
            records.append(dict(stage=stage,positive_label=yes,split=part,bank=bank,confluence=which,
                observed_rows=len(g),resolved=int(y.count()),positive=int(y.sum()),rate=y.mean(),
                days=g.day.nunique(),median_initial_distance=g.distance.median()))
    pd.DataFrame(records).to_csv(out/"trend_at_level.csv",index=False)


def run(out=OUT):
    f=pd.read_parquet(out/"events.parquet")
    groups=[g for _,g in f.groupby("day",sort=True)]
    rows=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n,frame in enumerate(pool.map(enrich_day,groups),1):
            rows.append(frame)
            if n%50==0:
                print(f"{n}/{len(groups)} dates enriched",flush=True)
    enriched=pd.concat(rows,ignore_index=True)
    assert len(enriched)==len(f) and enriched.event_id.is_unique
    part=out/"enriched.partial"
    enriched.to_parquet(part,index=False)
    part.replace(out/"enriched.parquet")
    audit(enriched,out)
    price_near_level(enriched,out)
    return enriched


if __name__=="__main__":
    run()
