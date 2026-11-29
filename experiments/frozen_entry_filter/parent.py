"""Replay the frozen mechanical organizer, then apply native protection on its offered slots."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0,str(ROOT/"experiments/entry_retest_study/forward"))
from experiments.entry_retest_study.forward import study as original
from experiments.entry_retest_study.forward import native_inputs as source
from experiments.renko_passage_atlas import map_build
from experiments.poi_contact_decision.data import scan, PRIORITY
from experiments.poi_stall_transfer.market import completed_spot_minutes
from spectrum.market.calendar import MarketCalendar

OUT = ROOT/"research_results/frozen_entry_filter"
ATLAS = ROOT/"research_results/renko_passage_atlas/forward"
NS, MIN = 10**9, 60*10**9
KEY=["date","signal_ns","scale","family"]


@lru_cache(maxsize=4)
def market(utc):
    new = utc>"2026-09-10"
    folder = (OUT if new else source.DEST)/"native"/utc
    q = pd.read_parquet(folder/"quotes.parquet")
    a = pd.read_parquet(folder/"admission.parquet")
    tr = pd.read_parquet(folder/"trades.parquet")
    info = json.loads((folder/"receipt.json").read_text())
    if new:
        # Prepared with all spot minutes enabled. Other source conditions are unchanged.
        allowed = a.entry_allowed.to_numpy()
    elif utc=="2026-09-01":
        # This fragment can only contribute the evening grid anchor for Sep 2.
        allowed = a.entry_allowed.to_numpy()
    else:
        grid = a.t_ns.to_numpy()
        book = source.read_book(utc)
        i = book["available_ns"].searchsorted(grid,"right")-1
        valid = (i>=0)&(grid-book["available_ns"][i]<=30*NS)&(book["bid_nano"][i]>0)&(
            book["ask_nano"][i]>book["bid_nano"][i])&(book["bid_size"][i]>0)&(book["ask_size"][i]>0)
        times = pd.to_datetime(grid,utc=True)
        lon,ny = times.tz_convert("Europe/London"),times.tz_convert("America/New_York")
        allowed = valid & ((a.available_ns.to_numpy()-grid)<=NS) & (grid>=info["selection_available_ns"]) & (
            lon.hour>=8) & (lon.dayofweek<5) & (ny.hour<17) & ~MarketCalendar().closed(grid)
    a=a[["t_ns","available_ns","epoch"]].copy()
    a["native_allowed"]=np.asarray(allowed,dtype=bool)
    return q,a,tr,info


def session_bucket(day, signals):
    flags=[]
    for name in ["asia","london","america"]:
        lo,hi=original.native.bounds(day,name)
        flags.append((signals>=lo)&(signals<hi))
    asia,london,america=flags
    return np.select([london&america,america,london,asia],["london_america","america","london","asia"],"other")


def day(day, spot, cutoff=None):
    native=original.native
    lo,hi=native.session_bounds_ns(day)
    if cutoff is not None:
        hi=min(hi,cutoff+1)
    dates=pd.date_range(pd.Timestamp(lo,tz="UTC").normalize(),pd.Timestamp(hi-1,tz="UTC").normalize()).strftime("%Y-%m-%d")
    cat={u:({"key":u,"market_payloads":{"quotes.parquet":"from_receipt"},"feature_sha256":"from_receipt"},
             {"file":{"sha256":"from_receipt"}}) for u in dates if
         ((OUT if u>"2026-09-10" else source.DEST)/"native"/u/"receipt.json").is_file()}
    cache={}
    def capture(catalog,utc,lo,hi):
        q,ad,tr,info=market(utc)
        sel=q[q.available_ns.between(lo,hi,inclusive="left")]
        selected_ad=ad.copy()
        mask=np.ones(len(ad),bool) if spot is None else np.isin(ad.t_ns.to_numpy()//MIN-1,spot)
        selected_ad["entry_allowed"]=ad.native_allowed.to_numpy()&mask
        refs={k:sel[k].to_numpy() for k in ["available_ns","epoch","segment_start","bid_nano","ask_nano"]}
        cache[utc]=(refs,selected_ad)
        return refs,selected_ad,selected_ad,pa.Table.from_pandas(tr[tr.ts_recv.between(lo,hi,inclusive="left")],
                         preserve_index=False),info
    with patch.object(native,"capture",capture),patch.object(native,"crossings",map_build._crossings):
        rows,_,_,_=native.day_rows(day,cat,cutoff=cutoff)
    if not rows:
        return pd.DataFrame()
    d=pd.DataFrame(rows).sort_values(["signal_ns","scale","family"]).reset_index(drop=True)
    d["origin_id"]=int(day.replace("-",""))*10000+np.arange(len(d))
    settled=d[d.exit_ns.ge(0)][["origin_id","exit_ns"]].rename(columns={"exit_ns":"closed_ns"})
    selected=original.rebuild.one_position(d,settled,list(zip(d.scale,d.family)),np.ones(len(d),bool))
    d=d[selected].copy()
    d["session_bucket"]=session_bucket(day,d.signal_ns.to_numpy())
    d["priority"]=[PRIORITY[(s,f)] for s,f in zip(d.scale,d.family)]
    day_zero={}
    parts=[]
    for utc,(q,ad) in cache.items():
        for left,right in native.runs(q):
            t=q["available_ns"][left:right]
            b=q["bid_nano"][left:right]
            a=q["ask_nano"][left:right]
            mid=(b+a)//2
            sym=market(utc)[3]["symbol"]
            zero=day_zero.setdefault(sym,mid[0])
            block=d[(d.segment_start==t[0])&(d.utc_date==utc)]
            for scale,g in block.groupby("scale"):
                _,points=map_build.structure(t,mid,zero,int(scale))
                times=g.signal_ns.to_numpy()
                j=points.available_ns.to_numpy().searchsorted(times,"right")-1
                assert (j>=0).all()
                np.testing.assert_array_equal(points.prior_bricks.to_numpy()[j],g.x_previous_run)
                for item,idx in zip(g.itertuples(),j):
                    eligible_ns=int(ad.available_ns.iat[ad.available_ns.to_numpy().searchsorted(item.signal_ns,"right")-1])
                    assert eligible_ns<=item.signal_ns and item.signal_ns-eligible_ns<=2*NS
                    status,_,tg,why,ex,cash,_,_=scan(t,b,a,item.entry_ns,item.side,-1)
                    ent_known=status!=5
                    ix=t.searchsorted(item.entry_ns, "right")-1
                    sig_idx=t.searchsorted(item.signal_ns)
                    spread_nano=int(a[sig_idx]-b[sig_idx])
                    assert t[sig_idx]==item.signal_ns and spread_nano/NS==item.x_spread
                    parts.append(dict(origin_id=item.origin_id,prior_seconds=float(points.prior_seconds.iat[idx]),
                        x_spread_nano=spread_nano,legacy_spread_f32=np.float32(spread_nano/NS),
                        prior_start_ns=int(points.pivot_ns.iat[idx])-int(round(points.prior_seconds.iat[idx]*NS)),
                        prior_pivot_ns=int(points.pivot_ns.iat[idx]),prior_available_ns=int(points.available_ns.iat[idx]),
                        admission_ns=eligible_ns,entry_known=ent_known,entry_bid=b[ix]/NS if ent_known else np.nan,
                        entry_ask=a[ix]/NS if ent_known else np.nan,hold_trigger_ns=tg,hold_reason=why,
                        hold_exit_ns=ex,hold_cash=cash,support_end_ns=t[-1]))
    original_cols=["origin_id",*KEY,"utc_date","symbol","epoch","segment_start","side","entry_ns","session_bucket",
                   "priority","x_spread","exit_ns"]
    result=d[original_cols].rename(columns={"exit_ns":"organizer_exit_ns"}).merge(pd.DataFrame(parts),
               on="origin_id",validate="one_to_one").sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    assert len(result)==len(d)
    assert (result.prior_start_ns<=result.prior_pivot_ns).all() and (result.prior_pivot_ns<=result.prior_available_ns).all()
    assert (result.prior_available_ns<=result.signal_ns).all()
    return result


def check_previous(control):
    base=pd.read_parquet(ATLAS/"parent.parquet",columns=["origin_id",*KEY,"x_spread","entry_ns","side",
                                                         "session_bucket","segment_start"])
    levels=pd.read_parquet(ATLAS/"map_features.parquet",columns=["origin_id","prior_seconds"])
    official=pd.read_parquet(ROOT/"research_results/poi_contact_decision/forward.parquet")
    cols=["origin_id","hold_cash","hold_exit_ns","hold_trigger_ns","hold_reason","entry_known","entry_bid","entry_ask","support_end_ns"]
    expected=base.merge(levels,on="origin_id",validate="one_to_one").merge(official[cols],on="origin_id",validate="one_to_one")
    z=control.merge(expected,on=KEY,validate="one_to_one",suffixes=("","_ref"))
    assert len(z)==len(control)==len(expected)==787
    checks=["x_spread","prior_seconds","entry_ns","side","session_bucket","hold_cash","hold_exit_ns","hold_trigger_ns",
            "hold_reason","entry_known","entry_bid","entry_ask","support_end_ns","segment_start"]
    for c in checks:
        if c=="session_bucket":
            np.testing.assert_array_equal(z[c],z[c+"_ref"])
        elif c=="x_spread":
            np.testing.assert_array_equal(z.legacy_spread_f32,z.x_spread_ref)
        elif z[c].dtype.kind=="f":
            np.testing.assert_allclose(z[c],z[c+"_ref"],equal_nan=True,atol=1e-9,rtol=0,err_msg=c)
        else:
            np.testing.assert_array_equal(z[c],z[c+"_ref"],err_msg=c)
    return checks


def write(df, stem):
    dest=OUT/(stem+".parquet")
    tmp=dest.with_suffix(".partial")
    df.to_parquet(tmp,index=False)
    tmp.replace(dest)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--extra-spot",type=Path,help="Verified same-source rows, one timestamp_ms per completed M1")
    args=parser.parse_args()
    # Original seven sessions always use the exact archived calendar for reproduction.
    oldspot=completed_spot_minutes()
    spot=oldspot
    if args.extra_spot:
        tab=(pd.read_parquet if args.extra_spot.suffix==".parquet" else pd.read_csv)(args.extra_spot)
        spot=np.union1d(oldspot,tab.timestamp_ms.to_numpy(dtype=np.int64)//60000)
    late=sorted(p.name for p in source.MAP.iterdir() if p.is_dir() and p.name>"2026-09-10")
    coverage=[]; evidence={}; template=None
    OUT.mkdir(parents=True,exist_ok=True)
    for previous,dates in [(True,source.DATES),(False,late)]:
        for mode in ["exact","gc_only"]:
            output=[]
            for date in dates:
                criterion=None if mode=="gc_only" else (oldspot if previous else spot)
                folder=(source.DEST if previous else OUT)/"native"/date
                if not (folder/"receipt.json").exists():
                    raise FileNotFoundError(folder/"receipt.json")
                ad=market(date)[1]
                ok=ad.native_allowed.to_numpy()
                known=np.ones(len(ad),bool) if criterion is None else np.isin(ad.t_ns.to_numpy()//MIN-1,criterion)
                allowed=int((ok&known).sum())
                frame=day(date,criterion) if allowed else pd.DataFrame()
                ncheck=0
                if len(frame):
                    template=frame.iloc[:0].copy()
                    stamp=int(frame.signal_ns.iloc[len(frame)//2])
                    cut=day(date,criterion,stamp)
                    cols=[*KEY,"side","x_spread","prior_seconds","session_bucket","admission_ns","prior_available_ns"]
                    prior=frame[frame.signal_ns.le(stamp)][cols].reset_index(drop=True)
                    pd.testing.assert_frame_equal(cut[cols].reset_index(drop=True),prior)
                    ncheck=len(prior)
                    output.append(frame)
                lo,hi=original.native.session_bounds_ns(date)
                preceding=str(pd.Timestamp(lo,tz="UTC").date())
                before=(source.DEST if preceding<="2026-09-10" else OUT)/"native"/preceding/"receipt.json"
                coverage.append(dict(mode=mode,period="previous" if previous else "new",date=date,
                                     preceding_utc_available=before.exists(),native_seconds=int(ok.sum()),
                                     authorized_seconds=allowed,offers=len(frame),prefix_verified=ncheck))
                print(mode,date,len(frame),"prefix",ncheck,flush=True)
            bank=pd.concat(output,ignore_index=True) if output else template.copy()
            name=("control_" if previous else "")+mode
            if previous and mode=="exact":
                evidence["prior_matched_fields"]=check_previous(bank)
            evidence[name]=dict(rows=len(bank),sha256=write(bank,name))
    pd.DataFrame(coverage).to_csv(OUT/"parent_days.csv",index=False)
    evidence.update(old_spot_last=str(pd.Timestamp(int(oldspot.max())*MIN,tz="UTC")),
                    extra_source=None if args.extra_spot is None else str(args.extra_spot),
                    new_dates=late,gate="latest published admission <=2s; previous completed UTC spot minute if exact")
    (OUT/"parent_receipt.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
