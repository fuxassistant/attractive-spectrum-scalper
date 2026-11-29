"""Eight complete calendar weeks of actual source/admission audit and matched weekly replay."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from experiments.poi_persistence.tighten import depth_cash
from experiments.poi_range_ssl.evaluate import marks
from experiments.poi_route_risk.prepare import CACHE, NS, ROOT, TAPE, catalog
from .later import OUT


PER = Path("research_results/poi_persistence")
SSL = Path("research_results/poi_range_ssl")
START = "2026-07-06"
END = "2026-08-31"


def week(date):
    return pd.to_datetime(date).dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def check_day(rec,src,origins,all_trades):
    date=src["date"]
    qt_path=ROOT/"market"/src["key"]/"quotes.parquet"
    tr_path=TAPE/(date+".parquet")
    assert sha(qt_path)==rec["market_payloads"]["quotes.parquet"]
    assert sha(tr_path)==src["sha"]
    quote=pq.read_table(qt_path,columns=["available_ns","bid_nano","ask_nano","valid","epoch"])
    t,bid,ask,valid,epoch=(quote[c].to_numpy() for c in quote.column_names)
    assert (np.diff(t)>=0).all()
    invalid=~valid | (bid<=0) | (ask<=bid)
    run=np.r_[0,np.flatnonzero(np.diff(t))+1]
    tail=np.r_[run[1:]-1,len(t)-1]
    ok=~np.logical_or.reduceat(invalid,run)&(epoch[run]==epoch[tail])
    repeats=len(t)-len(run)
    t,bid,ask,epoch=(v[tail] for v in (t,bid,ask,epoch))
    s=pd.read_parquet(CACHE/date/"seconds.parquet")
    time=s.t.to_numpy()
    assert (np.diff(time)==NS).all()
    rows=np.maximum(t.searchsorted(time,"right")-1,0)
    age=time-t[rows]
    supported=ok[rows]&(age>=0)&(age<=15*NS)
    np.testing.assert_array_equal(s.seg>=0,supported)
    np.testing.assert_allclose(s.bid,np.where(supported,bid[rows]/NS,np.nan),equal_nan=True,rtol=0,atol=0)
    np.testing.assert_allclose(s.ask,np.where(supported,ask[rows]/NS,np.nan),equal_nan=True,rtol=0,atol=0)
    qt_ns=int(rec["entry"]["selection"]["selection_available_ns"])
    assert s.t[s.entry].min()>=qt_ns
    tr=pd.read_parquet(tr_path)
    u=tr.ts_recv.to_numpy()
    qty=tr["size"].to_numpy()
    px=tr.price.to_numpy()
    assert (np.diff(u)>=0).all() and np.isfinite(px).all() and (px>0).all() and (qty>0).all()
    assert len(tr)==all_trades["trades"] and qty.sum()==all_trades["volume"]
    np.testing.assert_array_equal(tr.sec,(u-pd.Timestamp(date,tz="UTC").value+NS-1)//NS)

    # Direct volume-weighted replay from prints, including support-free windows at start of file.
    rng=np.random.default_rng(2237+pd.Timestamp(date).dayofyear)
    decision=s.t.searchsorted(origins.visit_ns)
    spread=s.ask-s.bid
    support=np.flatnonzero(s.entry)
    indices=np.unique(np.r_[0,len(s)-1, decision, rng.choice(support,20,replace=False),
                            spread.idxmin(),spread.idxmax()])
    london=pd.Timestamp(date+" 08:00",tz="Europe/London").value
    checks=0
    max_vw_error=max_sd_error=0.
    for i in indices:
        right=u.searchsorted(time[i],"right")
        for k in (60,300,1800,"lon"):
            start=london if k=="lon" else time[i]-k*NS
            left=min(right,u.searchsorted(start,"left" if k=="lon" else "right"))
            vals=px[left:right];w=qty[left:right]
            vw=np.average(vals,weights=w) if len(w) else np.nan
            sd=np.sqrt(np.average((vals-vw)**2,weights=w)) if len(w) else np.nan
            cached=s.at[i,f"vw{k}"]; cached_sd=s.at[i,f"sd{k}"]
            np.testing.assert_allclose(cached,vw,rtol=0,atol=5e-8,equal_nan=True)
            np.testing.assert_allclose(cached_sd,sd,rtol=0,atol=5e-5,equal_nan=True)
            if np.isfinite(vw):
                max_vw_error=max(max_vw_error,abs(cached-vw))
                max_sd_error=max(max_sd_error,abs(cached_sd-sd))
            if k==300:
                assert s.at[i,"volume300"]==w.sum()
            checks+=1
    np.testing.assert_array_equal(time[decision],origins.visit_ns)
    np.testing.assert_allclose(origins.mid,((s.ask+s.bid)/2).iloc[decision],rtol=0,atol=1e-12)
    assert s.entry.iloc[decision].all()
    for r,i in zip(origins.itertuples(),decision):
        assert i>=899 and np.all(s.seg.iloc[i-899:i+1]==r.seg)
        mid=((s.ask+s.bid)*.5).iloc[i-59:i+1]
        np.testing.assert_allclose([r.low,r.high,r.width],[mid.min(),mid.max(),np.ptp(mid)],rtol=0,atol=1e-9)
    return dict(date=date,symbol=src["symbol"],previous_same_contract=src["previous"],capture=src["key"],
                market_rows=quote.num_rows,repeated_receive_ns=repeats,invalid_publications=int(invalid.sum()),
                gaps_over_15s=int((np.diff(t)>15*NS).sum()),seconds=len(s),supported_seconds=int(supported.sum()),
                observed_quote_age_gt1s=int(((age>NS)&supported).sum()),entry_allowed_seconds=int(s.entry.sum()),
                trades=len(tr),volume=int(qty.sum()),repeated_print_times=int((np.diff(u)==0).sum()),
                origins=len(origins),unique_clocks=origins.visit_ns.nunique(),
                origins_age_over_1s=int((age[decision]>NS).sum()),
                max_origin_quote_age_s=float(age[decision].max()/NS) if len(decision) else np.nan,
                vwap_windows=checks,max_vwap_error=max_vw_error,max_sd_error=max_sd_error,
                admission_utc=pd.Timestamp(qt_ns,tz="UTC").isoformat(),
                max_origin_sec_before_london=int(max(0,london-origins.visit_ns.min())//NS) if len(origins) else 0)


def audit():
    all_sources=catalog()
    sources={r["date"]:r for r in all_sources}
    trades={r["date"]:r for r in json.loads((TAPE/"trades_manifest.json").read_text())["days"]}
    manifest=json.loads((ROOT/"manifest.json").read_text())
    captures={r["key"]:r for r in manifest["captures"]}
    origins=pd.read_parquet(SSL/"origins.parquet").query("date>=@START and date<@END")
    assert not origins.episode_id.duplicated().any() and not origins.duplicated(["date","visit_ns"]).any()
    assert origins.split.eq("test").all()
    calendar=[]
    for stamp in pd.date_range(START,END,inclusive="left",freq="D"):
        date=stamp.strftime("%Y-%m-%d")
        if date not in sources:
            calendar.append(dict(date=date,status="source_gap" if date=="2026-07-31" else "outside_weekday_cohort"))
            continue
        src=sources[date]
        record=check_day(captures[src["key"]],src,origins[origins.date==date],trades[date])
        calendar.append(dict(status="admitted",**record))
    daily=pd.DataFrame(calendar)
    daily["week"]=week(daily.date)
    daily.to_csv(OUT/"daily.csv",index=False)
    weekly=daily.groupby("week").agg(admitted_days=("symbol","count"),onsets=("origins","sum"),
           trades=("trades","sum"),trade_volume=("volume","sum"),quote_groups=("market_rows","sum"),
           checked_windows=("vwap_windows","sum"),cached_seconds=("seconds","sum"),
           supported_seconds=("supported_seconds","sum")).reset_index()
    weekly.to_csv(OUT/"weeks.csv",index=False)
    # Enumerate preceding Monday-start 8-calendar-week slices contained in the training catalog.
    alternatives=[]
    native_catalog=json.loads((ROOT/"training_catalog.json").read_text())["captures"]
    native_dates={r["date"] for r in native_catalog if r["eligible"]}
    for start in pd.date_range(min(sources), pd.Timestamp(max(sources))-pd.Timedelta(days=53),freq="W-MON"):
        ds=pd.bdate_range(start,periods=40).strftime("%Y-%m-%d")
        missing=[d for d in ds if d not in sources]
        native_missing=[d for d in ds if d not in native_dates]
        alternatives.append(dict(start=ds[0],last_weekday=ds[-1],admitted_weekdays=40-len(missing),
                                 absent_dates=" ".join(missing),native_eligible_weekdays=40-len(native_missing),
                                 absent_native_days=" ".join(native_missing)))
    pd.DataFrame(alternatives).to_csv(OUT/"calendar_candidates.csv",index=False)
    assert weekly.shape[0]==8 and weekly.onsets.sum()==len(origins)


def path_ledger(frame):
    frame=frame.sort_values(["date","visit_ns"]).reset_index(drop=True)
    state,cash=marks(frame,frame.eligible.to_numpy())
    return frame[["episode_id","date","visit_ns"]].assign(cash=cash,status=state,
            complete=~frame.date.isin(frame.loc[state==3,"date"]))


def pairs(frame,control,suite):
    result=[]
    for rule,g in frame.groupby("rule"):
        r=g.merge(control,on=["episode_id","date","visit_ns"],validate="one_to_one",suffixes=("","_base"))
        for key,s in r.groupby(week(r.date)):
            pair=s[s.complete & s.complete_base]
            result.append(dict(suite=suite,rule=rule,week=key,onsets=len(s),dates=s.date.nunique(),
                unknown=s.cash.isna().sum(),clean_days=s.loc[s.complete,"date"].nunique(),
                known_cash=s.cash.sum(),common_days=pair.date.nunique(),common_onsets=len(pair),
                paired_cash=pair.cash.sum() if len(pair) else np.nan,
                paired_base=pair.cash_base.sum() if len(pair) else np.nan,
                delta=(pair.cash-pair.cash_base).sum() if len(pair) else np.nan))
    return result


def weekly_accounts():
    all_ledgers=pd.read_parquet(PER/"account_ledger.parquet").query("date>=@START and date<@END and latency_ms==100")
    ledger=all_ledgers[all_ledgers.cohort=="all"]
    base=ledger[ledger.rule=="one_shot"][["episode_id","visit_ns","cash","date","complete"]]
    filtered=all_ledgers[all_ledgers.cohort=="previous_ssl"]
    filtered_base=filtered[filtered.rule=="one_shot"][["episode_id","visit_ns","cash","date","complete"]]
    pd.DataFrame(pairs(filtered,filtered_base,"5min_l1_after_prior_ssl")).to_csv(OUT/"weekly_prior_gate.csv",index=False)
    result=pairs(ledger,base,"5min_l1")
    depth=pd.read_parquet(PER/"depth_paths.parquet")
    reserve=pd.read_parquet(PER/"reserve_paths.parquet")
    starts=pd.read_parquet(PER/"paths.parquet").query("rule=='one_shot'")[["episode_id","latency_ms","visit_ns","eligible"]]
    reserve=reserve.merge(starts,on=["episode_id","latency_ms"],validate="one_to_one")
    reserve["rule"]="reserve"
    depth_quotes=pd.read_parquet(PER/"tighten_depth_receipts.parquet",columns=["date","exit_ns","bid2","ask2"])
    update=depth_cash(pd.read_parquet(PER/"tighten_paths.parquet"),depth_quotes.drop_duplicates())
    for name,d in (("5min_depth",depth),("5min_depth_reserve",reserve),("5min_depth_amend",update)):
        part=d.query("date>=@START and date<@END and latency_ms==100")
        arms=[path_ledger(g).assign(rule=arm) for arm,g in part.groupby("rule")]
        result.extend(pairs(pd.concat(arms),base,name))
    series=pd.read_parquet(PER/"depth_series_paths.parquet").query("date>=@START and date<@END and latency_ms==100").rename(columns={"arm":"rule"})
    series["complete"]=series.groupby(["rule","date"]).cash.transform("count").eq(series.groupby(["rule","date"]).cash.transform("size"))
    result.extend(pairs(series,series[series.rule=="once"][["episode_id","visit_ns","cash","date","complete"]],"15min_depth"))
    pd.DataFrame(result).to_csv(OUT/"weekly_accounts.csv",index=False)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    audit()
    weekly_accounts()
