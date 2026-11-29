"""Entry-anchored executable excursions corroborated by native Renko publications."""
import json

import numpy as np
import pandas as pd

from .audit import SRC, OUT, NS, EPS, read_book
from experiments.poi_route_risk.prepare import CACHE


def aligned_after_entry(query,clock,entry,side):
    times,directions = clock
    if not len(times):
        return np.zeros(len(query),dtype=bool)
    j = times.searchsorted(query,side="right")-1
    k = j.clip(min=0)
    return (j>=0)&(times[k]>entry)&(directions[k]==side)


def first_confirmation(times,pnl,aligned,floor,peak,dwell):
    """OHLC inference is unnecessary: path is piecewise constant between updates."""
    live = aligned & (pnl>=floor-EPS)
    begins = np.flatnonzero(live & ~np.r_[False,live[:-1]])
    ends = np.flatnonzero(live & ~np.r_[live[1:],False])+1
    for start,stop in zip(begins,ends):
        interval_end = times[min(stop,len(times)-1)]
        if interval_end-times[start]<dwell:
            continue
        hits = np.flatnonzero(pnl[start:stop]>=peak-EPS)
        if len(hits):
            return max(times[start]+dwell,times[start+hits[0]])
    return -1


def classify(row,book,changes,clocks):
    t,b,a,_,_,valid,breaks = book
    start = int(t.searchsorted(row.entry_ns))
    old = int(t.searchsorted(row.exit_ns))
    end = int(breaks[breaks.searchsorted(start,side="right")]-1)
    assert valid[start] and t[start]==row.entry_ns and t[old]==row.exit_ns and start<=old<=end
    bell = pd.Timestamp(f"{row.date} 17:00",tz="America/New_York").value
    requested = row.exit_ns+3600*NS
    cut = min(requested,bell,t[end])
    assert cut>=row.exit_ns
    marks = b if row.side==1 else a
    ix = changes[(changes>start)&(changes<=end)&(t[changes]<=cut)]
    query = np.unique(np.r_[t[start],t[ix],row.exit_ns,cut])
    rel = (marks[t.searchsorted(query,side="right")-1]-row.entry_px)*row.side/row.planned_risk
    alignment = {s:aligned_after_entry(query,clocks.get((row.seg,s),(np.array([]),np.array([]))),
                                      row.entry_ns,row.side) for s in (50,100,200,500)}
    stop = np.flatnonzero(rel<=-1+EPS)
    stop_time = int(query[stop[0]]) if len(stop) else -1
    small = first_confirmation(query,rel,alignment[50]&alignment[100],1,1,10*NS)
    large = first_confirmation(query,rel,alignment[200]&alignment[500],2,4,60*NS)
    end_at_close = query.searchsorted(row.exit_ns,side="right")
    for fast,slow,threshold,peak,dwell,revealed in ((50,100,1,1,10,small),(200,500,2,4,60,large)):
        prefix = first_confirmation(query[:end_at_close],rel[:end_at_close],
                                    (alignment[fast]&alignment[slow])[:end_at_close],threshold,peak,dwell*NS)
        assert prefix==(revealed if 0<=revealed<=row.exit_ns else -1)
    records = []
    for label,at,complete in (("at_original_close",row.exit_ns,True),
                              ("through_close_plus_60m",cut,cut==requested)):
        local_hit = 0<=small<=at
        large_hit = 0<=large<=at
        state = ("large" if large_hit else "censored" if not complete else
                 "local_only" if local_hit else "neither")
        records.append(dict(origin_id=row.origin_id,date=row.date,side=row.side,window=label,
                            parent_sign="gain" if row.parent_cash>0 else "loss" if row.parent_cash<0 else "flat",
                            full=complete,class_name=state,local_observed=local_hit,large_observed=large_hit,
                            local_ns=small if local_hit else -1,large_ns=large if large_hit else -1,
                            local_before_minus_1R=local_hit and (stop_time<0 or small<stop_time),
                            large_before_minus_1R=large_hit and (stop_time<0 or large<stop_time)))
    return records


def main():
    cat = {r["date"]:r for r in json.loads((SRC/"training_catalog.json").read_text())["captures"] if r["eligible"]}
    primary = pd.read_parquet(OUT/"origins.parquet").query("joint_favorable")
    records = []
    for day,g in primary.groupby("date"):
        book = read_book(cat[day]["key"],int(g.entry_ns.min())-NS,int(g.exit_ns.max())+3602*NS)
        _,b,a,*_ = book
        changes = np.r_[0,np.flatnonzero((b[1:]!=b[:-1])|(a[1:]!=a[:-1]))+1]
        bricks = pd.read_parquet(CACHE/day/"bricks.parquet",columns=["seg","sc","t","di"])
        clocks = {k:(grp.t.to_numpy(),grp.di.to_numpy()) for k,grp in bricks.groupby(["seg","sc"])}
        for row in g.itertuples():
            records.extend(classify(row,book,changes,clocks))
    d = pd.DataFrame(records)
    m = pd.read_parquet(OUT/"independent_audit_paths.parquet").query("h==60")
    both = d.merge(m[["origin_id","pre_mfe_R","total_mfe_R"]],validate="many_to_one")
    cap = np.where(both.window=="at_original_close",both.pre_mfe_R,both.total_mfe_R)
    assert (cap[both.large_observed]>=4-EPS).all() and (cap[both.local_observed]>=1-EPS).all()
    old = d[d.window=="at_original_close"].set_index("origin_id")
    later = d[d.window!="at_original_close"].set_index("origin_id")
    for col in ("local_ns","large_ns"):
        first = old[col]>=0
        assert later.loc[first,col].equals(old.loc[first,col])
    d.to_parquet(OUT/"confirmed_trends.parquet",index=False)
    summary = d.groupby(["window","parent_sign"]).agg(
        n=("origin_id","size"),complete=("full","sum"),censored=("class_name",lambda v:(v=="censored").sum()),
        neither=("class_name",lambda v:(v=="neither").sum()),local_only=("class_name",lambda v:(v=="local_only").sum()),
        large=("class_name",lambda v:(v=="large").sum()),local_observed=("local_observed","sum"),
        large_before_minus_1R=("large_before_minus_1R","sum"),local_before_minus_1R=("local_before_minus_1R","sum"))
    assert (summary.n==summary[["censored","neither","local_only","large"]].sum(axis=1)).all()
    summary.to_csv(OUT/"confirmed_trend_distribution.csv")
    transitions = old[["parent_sign","class_name"]].join(later[["class_name"]],lsuffix="_old",rsuffix="_later")
    transitions.value_counts(sort=False).rename("n").to_csv(OUT/"confirmed_trend_transitions.csv")
    print(summary.to_string())


if __name__=="__main__":
    main()
