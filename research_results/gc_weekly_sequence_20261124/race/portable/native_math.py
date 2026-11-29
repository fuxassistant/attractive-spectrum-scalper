"""Native example adapter. Source formulas below are copied by export_native.py from this study."""
import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa

HERE = Path(__file__).resolve().parent
NATIVE = HERE / "native"
NS, MIN, DELAY = 10**9, 60*10**9, 100_000_000
NEW_YORK = ZoneInfo("America/New_York")
OBSERVED_EARLY_CLOSE = {date(2026, 6, 19): time(12, 55)}
HORIZONS = [5, 15, 30, 60, 120]
CHANNELS = ["move", "range", "close_loc", "log_volume", "log_contracts_per_dollar", "aggressor", "mask"]
WINDOWS = {"asia": ("Asia/Tokyo", 9, 18), "london": ("Europe/London", 8, 17),
           "america": ("America/New_York", 8, 17)}
KEYS = ["origin_id", "date", "utc_date", "signal_ns", "symbol", "epoch", "segment_start", "scale", "family", "side"]


def example_catalog(manifest):
    output = {}
    for p in manifest["capture_provenance"]:
        utc = p["utc_date"]
        record = dict(key=p["capture"], entry={"selection": manifest["market"][utc]},
                      market_payloads={"quotes.parquet": p["tape_bbo_sha256"]}, feature_sha256=p["admission_sha256"])
        output[utc] = (record, {"file": {"sha256": p["tape_trades_sha256"]}})
    return output


def capture(catalog, utc, lo, hi):
    """Load the observed price changes and endpoints of original contiguous valid quote segments."""
    local_open = pd.Timestamp(lo, tz="UTC").tz_convert("America/New_York").date()
    day = (local_open + timedelta(days=1)).isoformat()
    qframe = pd.read_parquet(NATIVE / f"quotes_{day}.parquet", filters=[
        ("utc_date","=",utc), ("available_ns",">=",lo), ("available_ns","<",hi)])
    q = {k: qframe[k].to_numpy() for k in ["available_ns","epoch","segment_start"]}
    q["bid_nano"] = qframe.bid_tick.to_numpy(dtype=np.int64)*100_000_000
    q["ask_nano"] = qframe.ask_tick.to_numpy(dtype=np.int64)*100_000_000
    adm = pd.read_parquet(NATIVE / f"admission_{utc}.parquet",
                          filters=[("available_ns","<",hi)])
    prints = pd.read_parquet(NATIVE / f"trades_{utc}.parquet",
                             filters=[("ts_recv",">=",lo),("ts_recv","<",hi)])
    return q, adm, adm, pa.Table.from_pandas(prints, preserve_index=False), catalog[utc][0]["entry"]["selection"]


def runs(q):
    groups = q["segment_start"]
    if not len(groups):
        return []
    begin = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    return zip(begin, np.r_[begin[1:], len(groups)])



def session_bounds(day: date | str, *, observed_holidays: bool = True):
    """Return UTC [open, close) datetimes or None on weekends.

    The weekly template outside the studied month needs that month's broker
    holiday table before being used for historical admission.
    """
    if isinstance(day, str):
        day = date.fromisoformat(day)
    if day.weekday() >= 5:
        return None
    close = OBSERVED_EARLY_CLOSE.get(day, time(17)) if observed_holidays else time(17)
    start = datetime.combine(day - timedelta(days=1), time(18), NEW_YORK)
    end = datetime.combine(day, close, NEW_YORK)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


def session_bounds_ns(day: date | str, *, observed_holidays: bool = True):
    bounds = session_bounds(day, observed_holidays=observed_holidays)
    return tuple(int(t.timestamp()) * 10**9 for t in bounds) if bounds else None


def crossings(mid, step, reversal_steps):
    """Each tuple describes ALL chart bricks printed at one observed quote."""
    close = mid[0]
    previous = 0
    rows = []
    for i in range(1, len(mid)):
        delta = mid[i] - close
        steps = abs(delta) // step
        if steps == 0:
            continue
        direction = 1 if delta > 0 else -1
        reversing = previous == -direction
        skip = reversal_steps - 1 if reversing else 0
        if steps <= skip:
            continue
        opening = close + direction * skip * step
        close += direction * steps * step
        rows.append((i, opening, close, direction, previous, steps - skip))
        previous = direction
    # Open remainder is a measurement only; never a confirmed chart brick.
    rows.append((len(mid) - 1, close, mid[-1], 0, previous, 0))
    return rows


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else np.nan


def flow_features(t, mid, clock, cumulative_volume, cumulative_signed, first, start, end, last, side):
    """Intervals exclude their own start and include the signal print. All use actual midpoints."""
    t0, t1 = t[start], t[end]
    half = t0 + (t1 - t0) // 2
    left, split, right, previous, first_end = clock.searchsorted(
        [t0, half, t1, t[last], t[first]], side="right")
    volume = cumulative_volume[right] - cumulative_volume[left]
    early = cumulative_volume[split] - cumulative_volume[left]
    late = volume - early
    movement = side*(mid[end] - mid[start])/NS
    first_move = abs(mid[first] - mid[start])/NS
    last_move = abs(mid[end] - mid[last])/NS
    first_effort = ratio(cumulative_volume[first_end] - cumulative_volume[left], first_move)
    last_effort = ratio(cumulative_volume[right] - cumulative_volume[previous], last_move)
    duration = (t1-t0)/NS
    return dict(x_run_seconds=np.log1p(duration), x_run_dollars=movement, x_speed=ratio(movement,duration),
                x_log_volume=np.log1p(volume), x_contracts_per_dollar=ratio(volume,abs(movement)),
                x_last_contracts_per_dollar=last_effort, x_effort_change=np.log1p(last_effort)-np.log1p(first_effort),
                x_flow=ratio(side*(cumulative_signed[right]-cumulative_signed[left]),volume),
                x_early_flow=ratio(side*(cumulative_signed[split]-cumulative_signed[left]),early),
                x_late_flow=ratio(side*(cumulative_signed[right]-cumulative_signed[split]),late),
                x_volume_late_share=ratio(late,volume))


def cash_at_signal(t, bid, ask, signal, reverse, side):
    fill=signal+DELAY
    deadline=fill+900*NS
    is_reverse=reverse is not None and reverse<deadline
    trigger=max(fill,reverse) if is_reverse else deadline
    exit_ns=trigger+DELAY
    if exit_ns>t[-1]:
        return dict(entry_ns=fill,exit_ns=-1,label_available_ns=-1,exit_reason="unknown",label_known=False,
                    holding_s=np.nan,long=np.nan,short=np.nan,follow=np.nan)
    a,b=t.searchsorted([fill,exit_ns],side="right")-1
    long=(bid[b]-ask[a])/NS
    short=(bid[a]-ask[b])/NS
    return dict(entry_ns=fill,exit_ns=exit_ns,label_available_ns=exit_ns,exit_reason="reverse" if is_reverse else "timer15",
                label_known=True,holding_s=(exit_ns-fill)/NS,long=long,short=short,follow=long if side==1 else short)


def day_rows(day,catalog,cutoff=None):
    lo,hi=session_bounds_ns(day)
    if cutoff is not None:
        hi=min(hi,int(cutoff)+1)
    rows=[]; summaries={};sources=[];differences=[]
    for stamp in pd.date_range(pd.Timestamp(lo,tz="UTC").normalize(),pd.Timestamp(hi-1,tz="UTC").normalize()):
        utc=str(stamp.date())
        if utc not in catalog:
            continue
        q,adm,legacy,tr,selector=capture(catalog,utc,lo,hi)
        sym=selector["symbol"]
        clock=tr["ts_recv"].to_numpy()
        qty=tr["size"].to_numpy().astype(np.int64,copy=False)
        aggressor=tr["side"].to_numpy()
        assert np.all(np.diff(clock)>=0) and (qty>0).all()
        cumulative_volume=np.r_[0,qty.cumsum()]
        signed=qty*np.select([aggressor==66,aggressor==65],[1,-1],0)
        cumulative_signed=np.r_[0,signed.cumsum()]
        admission_ns=adm.available_ns.to_numpy()
        record,tr_record=catalog[utc]
        sources.append(dict(date=day,utc_date=utc,symbol=sym,capture=record["key"],
                            bbo_sha256=record["market_payloads"]["quotes.parquet"],trades_sha256=tr_record["file"]["sha256"],
                            admission_sha256=record["feature_sha256"],selector_ns=int(selector["selection_available_ns"])))
        for a,b in runs(q):
            t=q["available_ns"][a:b]
            bid=q["bid_nano"][a:b];ask=q["ask_nano"][a:b]
            mid=(bid+ask)//2
            high=np.maximum.accumulate(mid)/NS; low=np.minimum.accumulate(mid)/NS
            stats=summaries.setdefault(sym,dict(open=mid[0]/NS,zero=int(mid[0]),high=-np.inf,low=np.inf,close=np.nan))
            old_high,old_low=stats["high"],stats["low"]
            stats.update(high=max(old_high,high[-1]),low=min(old_low,low[-1]),close=mid[-1]/NS)
            for scale in (2,5):
                step=scale*NS
                align=np.flatnonzero((mid-stats["zero"])%step==0)
                if not len(align):
                    continue
                start=align[0]
                bricks=np.asarray(crossings(mid[start:],step,2))[:-1]
                if len(bricks)<2:
                    continue
                idx=start+bricks[:,0]
                starts=np.r_[0,np.flatnonzero(np.diff(bricks[:,3]))+1,len(bricks)]
                for g in range(1,len(starts)-1):
                    first,nxt=starts[g:g+2]
                    former=starts[g-1]
                    count=bricks[first:nxt,5].cumsum()
                    pivot_idx=idx[first-1]
                    reverse=t[idx[nxt]] if nxt<len(bricks) else None
                    extrema=bricks[starts[1:g+1]-1,2]/NS
                    for confirm in (2,3):
                        bar=first+count.searchsorted(confirm)
                        if bar>=nxt:
                            continue
                        k=idx[bar]; signal=t[k]; side=int(bricks[bar,3])
                        last=admission_ns.searchsorted(signal,"right")-1
                        if last<0 or signal-admission_ns[last]>2*NS or signal<int(selector["selection_available_ns"]):
                            continue
                        allowed=adm.entry_allowed.iat[last] and adm.epoch.iat[last]==q["epoch"][a]
                        old_allowed=legacy.entry_allowed.iat[last] and legacy.epoch.iat[last]==q["epoch"][a]
                        if allowed!=old_allowed:
                            differences.append(dict(date=day,utc_date=utc,signal_ns=signal,scale=float(scale),family="trend"+str(confirm),
                                admission_ns=admission_ns[last],final_native_allowed=bool(allowed),older_sort_allowed=bool(old_allowed)))
                        if not allowed:
                            continue
                        price=mid[k]/NS;h=max(old_high,high[k]);l=min(old_low,low[k]);w=max(.1,h-l)
                        distances=side*(extrema-price)/scale
                        ahead=distances[distances>0]
                        behind=-distances[distances<0]
                        flow=flow_features(t,mid,clock,cumulative_volume,cumulative_signed,idx[first],pivot_idx,k,idx[bar-1],side)
                        cash=cash_at_signal(t,bid,ask,signal,reverse,side)
                        rows.append(dict(date=day,utc_date=utc,signal_ns=signal,symbol=sym,epoch=q["epoch"][a],
                             segment_start=t[0],scale=float(scale),family="trend"+str(confirm),side=side,mid=price,
                             x_spread=(ask[k]-bid[k])/NS,x_previous_run=bricks[former:first,5].sum(),x_batch=bricks[bar,5],
                             x_stretch=side*(price-bricks[bar,2]/NS)/scale,
                             x_prior_run_seconds=np.log1p((t[pivot_idx]-t[idx[former]])/NS),
                             x_today_range=(h-l)/scale,x_today_progress=side*(price-stats["open"])/scale,
                             x_position=side*(2*(price-l)/w-1),x_nearest_hist_ahead=ahead.min() if len(ahead) else np.nan,
                             x_nearest_hist_behind=behind.min() if len(behind) else np.nan,**flow,**cash))
    return rows,[dict(date=day,symbol=sym,**values) for sym,values in summaries.items()],sources,differences


def add_previous(d,sessions):
    prev=(pd.to_datetime(d.date)-pd.offsets.BDay(1)).dt.strftime("%Y-%m-%d")
    prior=sessions.set_index(["date","symbol"]).reindex(pd.MultiIndex.from_arrays([prev,d.symbol]))
    prior=prior.reset_index(drop=True)
    width=(prior.high-prior.low).clip(lower=.1)
    d["x_prior_trend"]=d.side*(prior.close-prior.open)/width
    d["x_prior_mid"]=d.side*(d.mid-(prior.high+prior.low)/2)/d.scale
    d["x_prior_range"]=(prior.high-prior.low)/d.scale
    d["x_prior_edge"]=np.where(d.side>0,prior.high-d.mid,d.mid-prior.low)/d.scale
    d["x_prior_move"]=d.side*(d.mid-prior.close)/d.scale


def cut_points(h):
    return [i*h//4 for i in range(5)]


def bounds(day, name):
    if name=="day":
        return session_bounds_ns(day)
    tz,a,b=WINDOWS[name]
    return tuple(int(datetime.combine(pd.Timestamp(day).date(),time(hr),tzinfo=ZoneInfo(tz)).timestamp())*10**9 for hr in [a,b])


def safe_ratio(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b>1e-10)


def traces(g, bars):
    """Four disjoint closed-bar blocks inside each horizon, rising chronological order."""
    at=g.signal_ns.to_numpy();side=g.side.to_numpy();step=g.scale.to_numpy()
    t=bars.t_ns.to_numpy();av=bars.available_ns.to_numpy();epoch=bars.epoch.to_numpy()
    assert np.all(np.diff(av)>=0)
    active=bars.valid.to_numpy()
    # Equal run ID requires every minute through the current bar to be contiguous and supported.
    resets=np.r_[True,(np.diff(t)!=MIN)|(np.diff(epoch)!=0)|~active[1:]|~active[:-1]]
    run=resets.cumsum()
    j0=av.searchsorted(at,side="right")-1
    j=j0.clip(min=0)
    ok=(j0>=0)&active[j]&(epoch[j]==g.epoch.to_numpy())&(at-t[j]<=75*10**9)&(at>=bars.selector_ns.iloc[0])
    first_usable=g.segment_start.to_numpy()
    qty,imb=[np.r_[0,bars[k].to_numpy().cumsum()] for k in ["qty","imb"]]
    opens,closes=bars.o.to_numpy(),bars.c.to_numpy()
    out={}
    hi={};lo={}
    for h in HORIZONS:
        edges=cut_points(h)
        for k,(old,new) in enumerate(zip(edges,edges[1:])):
            n=new-old
            if n not in hi:
                hi[n]=bars.h.rolling(n).max().to_numpy()
                lo[n]=bars.l.rolling(n).min().to_numpy()
            end=j-(h-new);start=end-n+1;a=start.clip(min=0);b=end.clip(min=0)
            mask=ok&(start>=0)&(run[a]==run[j])&(t[a]-MIN>=first_usable)
            move=closes[b]-opens[a];width=hi[n][b]-lo[n][b]
            amount=qty[b+1]-qty[a];flow=imb[b+1]-imb[a]
            loc=np.where(width>0,2*safe_ratio(closes[b]-lo[n][b],width)-1,0.)
            values=[side*move/step,width/step,side*loc,np.log1p(amount),
                    np.log1p(safe_ratio(amount,np.abs(move))),side*safe_ratio(flow,amount)]
            pref=f"t_h{h:03d}_b{k}_"
            for key,v in zip(CHANNELS,values):out[pref+key]=np.where(mask,v,np.nan).astype("float32")
            out[pref+"mask"]=mask.astype("float32")
    return pd.DataFrame(out,index=g.index)


def context(g, bday):
    at=g.signal_ns.to_numpy();side=g.side.to_numpy();step=g.scale.to_numpy();mid=g.mid.to_numpy()
    d=g.date.iloc[0]
    clock=pd.to_datetime(at,utc=True);out={}
    for name in ["day",*WINDOWS]:
        start,end=bounds(d,name)
        if name!="day":
            local=clock.tz_convert(WINDOWS[name][0])
            minute=(local.hour*60+local.minute+local.second/60).to_numpy()
            angle=2*np.pi*minute/1440
            out["c_"+name+"_sin"]=np.sin(angle)
            out["c_"+name+"_cos"]=np.cos(angle)
            out["c_"+name+"_open"]=(at>=start)&(at<end)
            out["c_"+name+"_since_open_min"]=(at-start)/MIN
            out["c_"+name+"_to_close_min"]=(end-at)/MIN
        w=bday[bday.valid & (bday.t_ns-MIN>=start)&(bday.t_ns<=end)].copy()
        w["known_ns"]=np.maximum(w.available_ns.to_numpy(),w.selector_ns.to_numpy())
        w=w.sort_values(["known_ns","t_ns"])
        n=w.known_ns.to_numpy().searchsorted(at,side="right")
        elapsed=np.maximum(0,np.minimum(end,at)-start)/MIN
        if len(w):
            idx=(n-1).clip(min=0)
            hi=w.h.cummax().to_numpy()[idx];lo=w.l.cummin().to_numpy()[idx]
            qty=w.qty.cumsum().to_numpy()[idx];pv=w.turnover.cumsum().to_numpy()[idx]
            for key,level in [("high_dist",hi),("low_dist",lo),("vwap_dist",safe_ratio(pv,qty))]:
                out["o_"+name+"_"+key]=np.where(n>0,side*(mid-level)/step,np.nan)
        else:
            for key in ["high_dist","low_dist","vwap_dist"]:out["o_"+name+"_"+key]=np.full(len(at),np.nan)
        out["o_"+name+"_coverage"]=safe_ratio(n,elapsed)
    a=out["c_asia_open"];l=out["c_london_open"];n=out["c_america_open"]
    sess=np.select([l&n,n,l,a],["london_america","america","london","asia"],"other")
    for name in ["asia","london","america","london_america","other"]:
        out["c_session_"+name]=(sess==name)
    numeric=pd.DataFrame(out,index=g.index,dtype="float32")
    numeric["session_bucket"]=sess
    return numeric


def generate(o,bars):
    traces_list=[];clock_list=[]
    captures={day:g for day,g in bars.groupby("utc_date",sort=False)}
    for utc,g in o.groupby("utc_date",sort=False):
        b=captures[utc]
        assert g.symbol.nunique()==1 and g.symbol.iloc[0]==b.symbol.iloc[0]
        traces_list.append(traces(g,b))
    for (d,symbol),g in o.groupby(["date","symbol"],sort=False):
        start,end=bounds(d,"day")
        dates=[str(pd.Timestamp(ns,tz="UTC").date()) for ns in [start,end-1]]
        b=pd.concat([captures[u] for u in dict.fromkeys(dates) if u in captures])
        b=b[b.symbol.eq(symbol)]
        clock_list.append(context(g,b))
    traces_all=pd.concat(traces_list).reindex(o.index)
    clock_all=pd.concat(clock_list).reindex(o.index)
    return pd.concat([o[KEYS].copy(),traces_all,clock_all],axis=1)
