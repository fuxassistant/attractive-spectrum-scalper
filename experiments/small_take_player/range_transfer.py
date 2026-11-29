"""Transfer the existing post-target POI congestion organizer using all published routes."""
import numpy as np
import pandas as pd

from experiments.poi_exit_reentry.replay import load_native
from experiments.poi_route_risk.paths import trace
from experiments.poi_selfcrit_90.visits import common_state, runs
from .inputs import NS, OUT, RESULTS, folder


def first_visits(day,parents):
    seconds=pd.read_parquet(folder(day)/"seconds.parquet",columns=["t","seg","bid","ask","entry"])
    t,seg=(seconds[k].to_numpy() for k in ["t","seg"])
    mid=(seconds.ask.to_numpy()+seconds.bid.to_numpy())/2
    valid,compressed=common_state(mid,seg)
    entries=seconds.entry.to_numpy()
    found=set()
    for level,g in parents.groupby("target_zone"):
        near=np.r_[0,(np.abs(mid-level)<=1).cumsum()]
        dwell=np.r_[np.zeros(59,bool),near[60:]-near[:-60]>=30]
        intervals=runs(np.where(valid,(dwell & compressed).astype("int8"),-1))
        for r in g.itertuples():
            i=t.searchsorted(r.exit_ns,"right")-1
            if i<0 or seg[i]<0 or seg[i]!=r.seg:
                continue
            k=intervals[:,1].searchsorted(i,"right")
            if k==len(intervals):
                continue
            j=intervals[k,0]
            if j<=i or t[j]>r.exit_ns+5400*NS or seg[j]!=seg[i]:
                continue
            if j>=899 and seg[j]==seg[j-899] and entries[j]:
                found.add(int(t[j]))
    return sorted(found)


def september():
    dest=OUT/"range/transfer_seeds.parquet"
    if dest.exists():
        return pd.read_parquet(dest)
    past=pd.read_parquet(RESULTS/"poi_exit_reentry/origins.parquet",
                         columns=["date","seg","exit_ns","target_zone"],filters=[("exit_kind","==","target")])
    archived=pd.read_parquet(RESULTS/"poi_range_ssl/origins.parquet",columns=["date","visit_ns"])
    for day in ("2026-06-16","2026-08-11"):
        actual=first_visits(day,past[past.date==day])
        np.testing.assert_array_equal(actual,np.sort(archived.loc[archived.date.eq(day),"visit_ns"]))
    parents=pd.read_parquet(RESULTS/"poi_stall_transfer/parent_routes.parquet",
                            columns=["date","decision_ns","side","target_zone","take","stop","wide_stop","seg"])
    seeds=[]
    receipt=[]
    for day,g in parents.groupby("date"):
        tape=load_native(folder(day)/"quotes.parquet",g.decision_ns.min()-16*NS,g.decision_ns.max()+3603*NS)
        targets=[]
        for r in g.itertuples():
            j=tape.t.searchsorted(r.decision_ns,"right")-1
            if j<0 or tape.group[j]<0:
                continue
            end=min(tape.ends[tape.ends.searchsorted(j,"right")],tape.t.searchsorted(r.decision_ns+3603*NS,"right"))
            res=trace(tape.t[j:end],tape.bid[j:end]/NS,tape.ask[j:end]/NS,
                      r.decision_ns,r.side,r.take,r.stop,r.wide_stop,3600)
            for arm in ("base","wide"):
                if res[arm+"_kind"]=="target":
                    targets.append((res[arm+"_exit_ns"],r.seg,r.target_zone))
        observed=pd.DataFrame(targets,columns=["exit_ns","seg","target_zone"]).drop_duplicates()
        visits=first_visits(day,observed)
        receipt.append(dict(day=day,routes=len(g),realized_target_origins=len(observed),visits=len(visits)))
        seeds.extend((day,t) for t in visits)
    result=pd.DataFrame(seeds,columns=["date","visit_ns"])
    pd.DataFrame(receipt).to_csv(dest.parent/"transfer_coverage.csv",index=False)
    result.to_parquet(dest,index=False)
    return result
