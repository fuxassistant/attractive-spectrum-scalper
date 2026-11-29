"""Check independent spot recovery and the contemporaneous second venue's POI."""
import json

import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.build import eligible_births
from experiments.adaptive_poi_route.learn import daily_results
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS,index_at
from experiments.poi_return_trend.events import select_maps
from experiments.poi_reversal_cost.report import account
from .evaluate import totals,weeks
from .source import OUT
from .spot_basis import base
from .spot_native import DEST,materialize


def fresh(book,stamp):
    t,quotes,_,_,seg=book
    i=index_at(t,quotes,seg,stamp)
    j=t.searchsorted(stamp,"right")-1
    return i if i>=0 and j>=0 and stamp-t[j]<=NS else -1


def run():
    root=OUT/"spot/dom_study"
    coverage=pd.read_parquet(root/"market_coverage.parquet")
    births=pd.read_parquet(root/"births.parquet")
    source,marks=base()
    days=sorted(coverage.day.unique())
    f=source[source.day.isin(days)]
    evidence=[]
    thresholds=json.loads((OUT/"results/frozen_thresholds.json").read_text())["geometry"]
    for day,g in f.groupby("day"):
        week=coverage.set_index("day").loc[day,"week"]
        book,_,_=materialize(DEST/week,day)
        _,_,bid,ask,seg=book
        levels=eligible_births(day,"XAUUSD",births)
        gc=tape(day)
        raw,t,b,a,segment=gc
        known={}
        for r in g.itertuples():
            peak=r.signal-int(round(r.seconds*NS))
            gi=index_at(raw,t,segment,peak)
            gj=index_at(raw,t,segment,r.signal)
            assert min(gi,gj)>=0 and segment[gi]==segment[gj]
            gc_move=r.side*((a[gj]+b[gj])-(a[gi]+b[gi]))/20.
            assert gc_move>=2.-1e-7
            if r.origin_ns not in known:
                i=fresh(book,r.origin_ns)
                if i<0:
                    known[r.origin_ns]={}
                else:
                    mid=(bid[i]+ask[i])/20.
                    known[r.origin_ns]={q["side"]:(q["center"],mid) for q in select_maps(levels,mid,r.origin_ns)
                                        if q["bank"]=="clock"}
            mapped=known[r.origin_ns].get(int(r.id.rsplit("_",1)[-1]))
            distance=np.nan if mapped is None else (mapped[0]-mapped[1])-(r.center-r.origin_mid)
            for lag in (0,NS):
                i,j=fresh(book,peak-lag),fresh(book,r.signal-lag)
                quote_ok=min(i,j)>=0 and seg[i]==seg[j]
                move=r.side*((ask[j]+bid[j])-(ask[i]+bid[i]))/20. if quote_ok else np.nan
                evidence.append(dict(id=r.id,day=day,signal=r.signal,seconds=r.seconds,lag_seconds=lag/NS,
                                     gc_move=gc_move,spot_move=move,poi_difference=distance,
                                     wide=r.prob>=thresholds["wide"],returns=r.returns,side=r.side))
    data=pd.DataFrame(evidence)
    data.to_parquet(root/"cross_confirmation_inputs.parquet",index=False,compression="zstd")
    splits=[];wks=[]
    joined=data.merge(marks,on="id",validate="many_to_many")
    assert joined.set_index(["id","lag_seconds","cap"]).index.is_unique
    for (lag,cap),p in joined[joined.wide].groupby(["lag_seconds","cap"]):
        known=p.spot_move.notna()
        mapped=p.poi_difference.notna()
        near=p.poi_difference.abs()<=.50+1e-8
        motion=p.spot_move>=1.-1e-8
        masks={"all":np.ones(len(p),bool),"motion_known":known,"moves_with":known&motion,
               "no_motion_confirmation":known&~motion,"map_known":mapped,"map_aligned":mapped&near,
               "map_diverges":mapped&~near,"both_available":known&mapped,"both_confirm":known&mapped&near&motion}
        for label,mask in masks.items():
            q=p[mask]
            ledger=account(q)
            daily=daily_results(ledger,days)
            weekly=weeks(daily)
            tag=dict(rule=label,lag_seconds=lag,cap=cap)
            splits.append(dict(**tag,offered=len(q),returns_known=q.returns.count(),physical=q.returns.mean(),
                               median_spot_move=q.spot_move.median(),median_recovery_seconds=q.seconds.median(),
                               **totals(daily,weekly,ledger)))
            wks.append(weekly.reset_index().assign(**tag))
    pd.DataFrame(splits).to_csv(root/"cross_confirmation_accounts.csv",index=False)
    pd.concat(wks).to_csv(root/"cross_confirmation_weeks.csv",index=False)


if __name__=="__main__":run()
