"""Construct one causal row at each observed acceptance and separate path outcomes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.calendar import market_clocks
from experiments.landmark_level_routes.paths import NS, index_at
from experiments.landmark_regimes.calendar import session
from experiments.small_take_player.inputs import ARCH, RESULTS, ROOT
from .features import QuoteContext
from .replay import accepted_attempts, evaluate_arm

OUT = RESULTS / "adaptive_poi_route"
MIN = 60*NS
ARMS = ("fixed_15","fixed_clock","poi_clock","edge_clock","poi_edge_clock",
        "poi_edge_session","trail_edge_session","shifted_edge_clock")


def catalog():
    records = json.loads((ARCH/"manifest.json").read_text())["captures"]
    complete = [x for x in records if x["status"]=="COMPLETE" and not x["entry"]["selection"]["context_only"]]
    days = Counter(x["entry"]["selection"]["date"] for x in complete)
    path = ROOT/".local_archive/research-2026-10-26/reports/full_mbo_v1/audit_20261016/training_admission_overlay.json"
    audit = {x["key"] for x in json.loads(path.read_text())["captures"] if x["audit_eligible"]}
    trained = {x["key"] for x in json.loads((ARCH/"training_catalog.json").read_text())["captures"] if x["eligible"]}
    return {x["entry"]["selection"]["date"]:x["entry"]["selection"] for x in complete
            if days[x["entry"]["selection"]["date"]]==1 and x["key"] in audit & trained}


def select_poi(births, bank, signal_ns, executable, side, buffer):
    """Closest distinct published zone with sufficient forward clearance after spread."""
    past = births[(births.published<=signal_ns)&(births.bank==bank)].copy()
    past["distance"] = side*(past.bin*.5-executable)-.5
    ahead = past[past.distance>=buffer-1e-8].sort_values(
        ["distance","published","source","kind"],ascending=[True,False,True,True])
    if ahead.empty:
        return np.nan,np.nan,-1,"",0
    found = ahead.iloc[0]
    count = past.loc[past.bin==found.bin,"day"].nunique()
    return float(found.bin*.5-side*.5),float(found.distance),int(found.published),f"{found.source}:{found.kind}",int(count)


def simulate(data, row):
    signal, side = row["signal_ns"], row["side"]
    session_end, next_clock = row["close_ns"],row["next_clock_ns"]
    edge_stop = row["edge"]-side*row["guard_distance"]
    poi, shifted = row["poi_target"],row["shifted_target"]
    setups = (
        ("fixed_15",min(signal+15*MIN,session_end),{}),
        ("fixed_clock",next_clock,{}),
        ("poi_clock",next_clock,dict(target=poi)),
        ("edge_clock",next_clock,dict(stop=edge_stop)),
        ("poi_edge_clock",next_clock,dict(target=poi,stop=edge_stop)),
        ("poi_edge_session",session_end,dict(target=poi,stop=edge_stop)),
        ("trail_edge_session",session_end,dict(take_distance=np.inf,stop=edge_stop,
                                               trail_gap=max(row["spread"],row["median_minute_range"]))),
        ("shifted_edge_clock",next_clock,dict(target=shifted,stop=edge_stop)),
    )
    outputs = []
    for name,deadline,settings in setups:
        if "target" in settings and not np.isfinite(settings["target"]):
            result = dict(entry_ns=-1,entry_px=np.nan,trigger_ns=-1,exit_ns=-1,exit_px=np.nan,
                          pnl=np.nan,known=False,status="UNAVAILABLE",take_px=np.nan,stop_px=np.nan,
                          final_stop_px=np.nan,deadline_ns=deadline,mfe=np.nan,mae=np.nan)
        else:
            result = evaluate_arm(data,signal,side,deadline,**settings)
        outputs.append(dict(candidate_id=row["candidate_id"],day=row["day"],split=row["split"],
                            signal_ns=signal,arm=name,side=side,**result))
    return outputs


def one_day(day, source, births, data=None):
    if data is None:
        data = tape(day)
    raw, t, bid, ask, seg = data
    start = pd.Timestamp(day,tz="UTC").value
    opened = pd.Timestamp(day+" 08:00",tz="Europe/London").value
    end = pd.Timestamp(day+" 16:00",tz="America/New_York").value
    split = "train" if day<"2026-04-01" else ("cal" if day<"2026-06-01" else "test")
    k = index_at(raw,t,seg,opened)
    end_index = index_at(raw,t,seg,end)
    first = np.flatnonzero((t>=start)&(t<opened)&(seg>=0))
    selected = opened>=int(source["selection_available_ns"])
    ref_ok = bool(len(first) and k>=0 and t[first[0]]-start<=15*NS and seg[first[0]]==seg[k])
    day_ok = bool(k>=0 and end_index>=k and seg[end_index]==seg[k])
    coverage = dict(day=day,split=split,symbol=source["symbol"],reference_complete=ref_ok,
                    day_complete=day_ok,selection_known=selected,reason="NO_ATTEMPTS",candidates=0)
    if not (selected and ref_ok):
        coverage["reason"] = "UNPUBLISHED_CONTRACT" if not selected else "NIGHT_GAP"
        return [],[],coverage
    mid = (bid+ask)/20.
    low,high = float(mid[first].min()),float(mid[first].max())
    # Only pause once the first discontinuity arrives. Earlier candidates remain eligible.
    right = t.searchsorted(end,"right")
    breaks = np.flatnonzero(seg[k:right]!=seg[k])
    if len(breaks):
        right = k+breaks[0]
    until = end if day_ok else int(t[right-1])
    calendar = [(stamp,name) for stamp,name in market_clocks(day) if opened<=stamp<end]+[(end,"NY16")]
    times = np.array([stamp for stamp,_ in calendar])
    context = QuoteContext(raw,t,bid,ask,seg,day_start_ns=start,london_open_ns=opened)
    rows, outcomes = [],[]
    for side,edge in ((1,high),(-1,low)):
        xs = accepted_attempts(t[k:right],side*(mid[k:right]-edge),opened,until)
        for touch,signal,ordinal in xs:
            ix = index_at(raw,t,seg,signal)
            if ix<0 or seg[ix]!=seg[k] or signal>=end:
                continue
            ask_now,bid_now = ask[ix]/10.,bid[ix]/10.
            spread = ask_now-bid_now
            # Estimate the observed 1-minute swing from five completed rolling minutes.
            sample = mid[t.searchsorted(signal-np.arange(300,-1,-1)*NS,"right")-1]
            swings = [np.ptp(sample[j:j+61]) for j in range(0,300,60)]
            scale = float(np.median(swings))
            guard = max(spread,.5*scale)
            mark = ask_now if side==1 else bid_now
            poi,dist,pub,origin,n_days = select_poi(births,"clock",signal,mark,side,guard)
            shifted,_,_,_,_ = select_poi(births,"shift",signal,mark,side,guard)
            cx = context.at(signal,side,poi_price=poi if np.isfinite(poi) else None,
                            poi_published_ns=pub if pub>=0 else None)
            wall, clockname = calendar[times.searchsorted(signal,"right")]
            row = dict(candidate_id=f"{day}_{side:+d}_{ordinal:03d}",day=day,split=split,symbol=source["symbol"],
                       signal_ns=signal,touch_ns=touch,side=side,attempt=ordinal,edge=edge,
                       night_low=low,night_high=high,night_width=high-low,
                       distance_edge=side*(mid[ix]-edge),accept_seconds=(signal-touch)/NS,
                       decision_bid=bid_now,decision_ask=ask_now,spread=spread,guard_distance=guard,
                       median_minute_range=scale,poi_target=poi,poi_center=poi+.5*side,poi_distance=dist,
                       poi_source=origin,poi_published_ns=pub,poi_days=n_days,shifted_target=shifted,
                       phase=session(np.array([signal]),day)[0],next_clock=clockname,next_clock_ns=wall,
                       minutes_to_clock=(wall-signal)/MIN,open_ns=opened,close_ns=end,
                       minutes_from_london=(signal-opened)/MIN,**cx)
            for alias,key in (("range5","x_range5_usd"),("efficiency5","x_efficiency5"),
                              ("churn5","x_spread_churn_s"),("dwell5","x_dwell5_s"),
                              ("renko2_bodies","x_renko2_bodies_5m"),("renko2_side","x_renko2_side"),
                              ("renko2_age","x_renko2_age_s")):
                row[alias]=cx[key]
            row["drift5"]=side*cx["x_move5_usd"]
            rows.append(row)
            outcomes.extend(simulate(data,row))
    coverage.update(candidates=len(rows),reason="CANDIDATES" if rows else ("DAY_GAP" if not day_ok else "NO_ATTEMPTS"))
    return rows,outcomes,coverage


def read_births(sources):
    folder = RESULTS/"landmark_level_routes"/"births"
    return pd.concat([pd.read_parquet(folder/(day+".parquet")) for day in sorted(sources)
                      if (folder/(day+".parquet")).exists()],ignore_index=True)


def eligible_births(day, symbol, births):
    monday = pd.Timestamp(day) - pd.Timedelta(days=pd.Timestamp(day).weekday() + 7)
    return births[(births.symbol == symbol) & births.day.between(str(monday.date()), day)]


def run(output=OUT, only_days=None, workers=2):
    sources = catalog()
    births = read_births(sources)
    days = sorted(sources if only_days is None else only_days)
    def build_date(day):
        subset = eligible_births(day, sources[day]["symbol"], births)
        return one_day(day,sources[day],subset)
    all_rows, all_outcomes, coverage = [],[],[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(rows,outcomes,receipt) in enumerate(pool.map(build_date,days),1):
            all_rows.extend(rows); all_outcomes.extend(outcomes); coverage.append(receipt)
            if i%25==0: print(f"{i}/{len(days)} days, {len(all_rows)} candidates",flush=True)
    out = Path(output); out.mkdir(exist_ok=True,parents=True)
    x = pd.DataFrame(all_rows).sort_values(["signal_ns","candidate_id"]).reset_index(drop=True)
    y = pd.DataFrame(all_outcomes)
    assert x.candidate_id.is_unique and not y.duplicated(["candidate_id","arm"]).any() and len(y)==len(x)*len(ARMS)
    assert (x.poi_published_ns<=x.signal_ns).all()
    assert np.allclose(y.loc[y.known,"pnl"],((y.exit_px-y.entry_px)*y.side)[y.known])
    assert y[y.known].groupby("candidate_id").entry_px.nunique().eq(1).all()
    for nm,df in (("candidates",x),("outcomes",y)):
        tmp=out/(nm+".partial");df.to_parquet(tmp,index=False);tmp.replace(out/(nm+".parquet"))
    pd.DataFrame(coverage).to_csv(out/"coverage.csv",index=False)
    print(x.groupby("split").size(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days",nargs="+");parser.add_argument("--workers",type=int,default=2);parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    run(args.output,args.days,args.workers)
