"""Reconstruct September candidates, publishing decision variables and labels separately."""
from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.build import catalog, read_births
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT, NS, index_at
from experiments.poi_return_trend.events import one_day
from experiments.poi_reversal_cost.boundary import after_contact
from experiments.poi_reversal_cost.build import OUT as OLD, decisions, marks
from experiments.poi_reversal_cost.contact import exit_contact
from experiments.poi_reversal_cost.replay import detect
from .source import OUT

DECISION = ("id","day","bank","kind","clock","side","signal","peak","remain","spread","seconds","eff",
            "spread_change","flips","range30","drift30","minutes","prior_visits")
SOURCE = ("symbol","center","deadline_ns","next_clock","phase","origin_ns","origin_mid","published_ns",
          "source","age_min","prior_births","prior_days","prior_kinds","prior_60m_dwell_s","touch_ns","depart_ns",
          "depart_side","depart_status","approach_1m","approach_5m","depart_approach_1m","depart_approach_5m")


def prepare(item,births):
    day,source = item
    data = tape(day)
    raw,t,b,a,segment = data
    mid = (b+a)/20.
    events,_,slots = one_day(day,source,births,data)
    candidates, outcomes, paths = [], [], []
    for event in events:
        r = SimpleNamespace(**event)
        start = int(r.depart_ns)
        if start < 0 or start+LAT >= r.deadline_ns:
            continue
        i = index_at(raw,t,segment,start)
        end = t.searchsorted(r.deadline_ns,"left")
        assert i>=0 and end>i
        outward = r.depart_side*(mid[i:end]-r.center)
        ix,peaks,elapsed,eff = detect(t[i:end],outward,segment[i:end],0,len(outward),start,4.)
        if ix[2]<0:
            continue
        j = i+ix[2]
        stamp = max(start,t[j])
        if stamp+LAT >= r.deadline_ns:
            continue
        rec = decisions(data,r,stamp,j,peaks[2],elapsed[2],eff[2],4,"turn2",mid)
        observed = {k:rec[k] for k in DECISION}
        observed.update({k:event[k] for k in SOURCE})
        observed["mid"] = mid[j]
        observed["region_history_complete"] = day < "2026-09-21"
        candidates.append(observed)
        side = rec["side"]
        out = dict(id=rec["id"],day=day,bank=r.bank,return_status=r.return_status,returns=rec["returns"],
                   return_ns=r.return_ns,resolution_ns=r.resolution_ns,return_max_excursion=r.return_max_excursion)
        for name in ("lip","trail","common","average","pyramid"):
            out[name] = rec[name]
            out[name+"_end"] = rec[name+"_end"]
        outcomes.append(out)
        for cap in (2.,4.,8.,np.inf):
            cash,exit_ns,status = exit_contact(data,stamp,r.deadline_ns,side,r.center,cap)
            common = dict(id=rec["id"],day=day,bank=r.bank,cap=cap)
            line = dict(**common,gap=0.,pnl=cash,end=exit_ns,status=status)
            marks(data,stamp,exit_ns,side,line) if exit_ns>=0 else None
            paths.append(line)
            if cap==4 or np.isinf(cap):
                for gap in (.5,1.,2.):
                    pnl,leave = after_contact(data,stamp,r.deadline_ns,side,gap,cash,exit_ns,status)
                    paths.append(dict(**common,gap=gap,pnl=pnl,end=leave,status=status))
    return candidates,outcomes,paths,slots,events


def parity(x,y,deals):
    historic = pd.read_parquet(OLD / "signals.parquet").query("radius==4 and mode=='turn2' and day=='2026-09-01'")
    a = x.set_index("id").sort_index()
    b = historic.set_index("id").sort_index()
    assert len(a)>0 and a.index.equals(b.index)
    for key in DECISION[1:]:
        if pd.api.types.is_numeric_dtype(a[key]):
            np.testing.assert_allclose(a[key],b[key],rtol=0.,atol=1e-10,equal_nan=True)
        else:
            assert a[key].equals(b[key]),key
    np.testing.assert_allclose(y.set_index("id").loc[b.index,"returns"],b.returns,equal_nan=True)
    old = pd.read_parquet(OLD/"contact_orders.parquet").query("day=='2026-09-01' and radius==4 and mode=='turn2'").set_index(["id","cap"]).sort_index()
    new = deals.query("bank=='clock' and gap==0").set_index(["id","cap"]).sort_index()
    assert old.index.equals(new.index)
    np.testing.assert_allclose(old[["pnl","end","status"]],new[["pnl","end","status"]],equal_nan=True,rtol=0,atol=1e-10)
    return dict(date="2026-09-01",signals=len(a),native_orders=len(old),decision_columns=list(DECISION),
                cash_and_maturity_match=True)


def run():
    early = catalog()
    census = json.loads((OUT/"inputs/contract_census.json").read_text())
    late = {r["date"]:r for r in census if r["matches_cache"] and r["source_condition"]=="available"}
    assert late, "No verified new market"
    sources = {"2026-09-01":early["2026-09-01"],**late}
    births = read_births({**early,**late})
    with ThreadPoolExecutor(2) as pool:
        batches = list(pool.map(lambda item:prepare(item,births),sources.items()))
    tables = [pd.DataFrame([r for day in batches for r in day[i]]) for i in range(5)]
    x,y,trades,slots,events = tables
    baseline = parity(*(df[df.day=="2026-09-01"] for df in (x,y,trades)))
    assert x.id.is_unique and y.id.is_unique and set(x.id)==set(y.id)
    assert (x.signal>=x.depart_ns).all() and (x.depart_ns>=x.touch_ns).all()
    assert (x.published_ns<=x.origin_ns).all() and (x.signal < x.deadline_ns).all()
    assert (x.side==-x.depart_side).all()
    ydir = OUT/"outcomes"
    ydir.mkdir(exist_ok=True)
    for frame,path in zip(tables,[OUT/"inputs/decisions.parquet",ydir/"labels.parquet",ydir/"orders.parquet",
                                  OUT/"inputs/origin_slots.parquet",ydir/"all_event_routes.parquet"]):
        # selected count uses only the map and observed time at slot open
        frame = frame[frame.day>"2026-09-01"]
        frame.to_parquet(path,index=False,compression="zstd")
    (OUT/"inputs/reference_reproduction.json").write_text(json.dumps(baseline,indent=2))


if __name__=="__main__":
    run()
