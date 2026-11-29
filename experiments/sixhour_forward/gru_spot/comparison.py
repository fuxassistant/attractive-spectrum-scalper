"""Break out source timing, measured crossing costs, and common supported hours."""
import hashlib
import json

import numpy as np
import pandas as pd

from .fixed import schedule
from .market import DEST,NATIVE,RUN,WEEKS


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run():
    market=schedule()
    orders=pd.read_parquet(DEST/"fixed_orders.parquet").query("model=='enriched_adaptive'")
    episodes=pd.read_parquet(DEST/"fixed_episodes.parquet").query("model=='enriched_adaptive' and episode>=0")
    episodes=episodes[episodes.spot_held_gap.notna()]
    marks=orders.merge(market,on=["week","day","available_ms"],validate="one_to_one")
    marks["spot_mid_cash"]=-marks.delta*(marks.fill_bid+marks.fill_ask)/2
    marks["gc_mid_cash"]=-marks.delta*(marks.gc_fill_bid+marks.gc_fill_ask)/2
    marks["gc_crossing_cost"]=marks.gc_mid_cash-marks.gc_cash
    marks["source_mid_cash"]=marks.source_cash+marks.quantity*.1
    marks["spot_spread"]=marks.fill_ask-marks.fill_bid
    marks["gc_spread"]=marks.gc_fill_ask-marks.gc_fill_bid
    q=market.copy()
    q["joint"]=q.decision_segment.notna()&q.gc_route_known.eq(True)&q.gc_dec_seg.ge(0)
    q["spot"]=q.decision_segment.notna()
    q["gc"]=q.gc_route_known.eq(True)&q.gc_dec_seg.ge(0)
    q["utc_hour"]=pd.to_datetime(q.available_ms,unit="ms",utc=True).dt.hour
    q.groupby(["day","utc_hour"],as_index=False).agg(clocks=("joint","size"),spot=("spot","sum"),gc=("gc","sum"),
        joint=("joint","sum")).to_csv(DEST/"hourly_support.csv",index=False)
    res=[]
    keys=["week","day","episode"]
    for scope in ("paired_endpoint","sufficient_gc_top","both_continuous","spot_quarantine","both_fresh_continuous"):
        common=episodes.spot.notna()&episodes.gc_top.notna()
        if scope in ("sufficient_gc_top","both_continuous","both_fresh_continuous"):common&=episodes.gc_strict.notna()
        if scope in ("both_continuous","both_fresh_continuous"):
            common&=episodes.spot_held_gap.eq(False)&episodes.gc_held_gap.eq(False)
        if scope=="spot_quarantine":common&=episodes.quarantine_valid.eq(True)
        if scope=="both_fresh_continuous":common&=episodes.spot_fresh.eq(True)
        chosen=episodes[common][keys]
        selected=marks.merge(chosen,on=keys,validate="many_to_one")
        for week,g in [*selected.groupby("week"),("all",selected)]:
            n=g.quantity.sum()
            row=dict(scope=scope,week=week,known_episodes=len(g[keys].drop_duplicates()),days=g.day.nunique(),
                changes=len(g),turnover=n,reversals=g.flip.sum(),source_gross=g.source_mid_cash.sum(),
                source_fee=n*.1,source=g.source_cash.sum(),spot_gross=g.spot_mid_cash.sum(),
                observed_spot_halfspreads=g.halfspread.sum(),spot_depth_impact=g.depth_slippage.sum(),
                spot_net=g.spot_cash.sum(),gc_gross=g.gc_mid_cash.sum(),observed_gc_halfspreads=g.gc_crossing_cost.sum(),
                gc_net=g.gc_cash.sum(),median_spot_spread=g.spot_spread.median(),median_gc_spread=g.gc_spread.median(),
                median_fill_age_ms=g.fill_age_ms.median(),spot_ages_over_one_second=g.fill_age_ms.gt(1000).sum())
            assert abs(row["spot_gross"]-row["observed_spot_halfspreads"]-row["spot_depth_impact"]-row["spot_net"])<1e-6
            assert abs(row["gc_gross"]-row["observed_gc_halfspreads"]-row["gc_net"])<1e-6
            res.append(row)
    pd.DataFrame(res).to_csv(DEST/"matched_decomposition.csv",index=False)
    hashes={}
    for week in WEEKS:
        path=RUN/"weeks"/week
        hashes[week]={k:digest(p) for k,p in {"source_orders":path/"enriched_adaptive_decisions.parquet",
            "source_weights":path/"adaptive.pt","spot_receipt":NATIVE/week/"receipt.json",
            "reconstructed_fills":DEST/(week+"_depth.parquet")}.items()}
    (DEST/"provenance.json").write_text(json.dumps(dict(schedule=digest(DEST/"schedule.parquet"),
        original_run=str(RUN),weekly=hashes),indent=2))


if __name__=="__main__":run()
