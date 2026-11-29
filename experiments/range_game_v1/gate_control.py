"""Calibration-matched counterfactual: remove the structural activation filter."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from . import state,admission,manager
from .run import OUT,CAL,CHECK,cohorts,digest
from experiments.amplitude_player_v1.account import date_interval


def offers(slots):
    valid,touch=admission._masks(slots)
    return valid&(touch!=0)&(np.arange(120)<=111)[None,:]


def first(mask):
    return np.where(mask.any(axis=1),np.argmax(mask,axis=1),-1)


def calibrate(slots,model):
    activity,net=admission._scores(slots,model)
    onset=admission._gates(activity,*admission._masks(slots),model["activity_floor"])[1]
    gated=(onset>=0)&(net>model["active_floor"])
    target=int(gated.any(axis=1).sum())
    allowed=offers(slots)
    maximum=np.where(allowed,net,-np.inf).max(axis=1)
    distinct,n=np.unique(maximum[np.isfinite(maximum)],return_counts=True)
    if not len(n):
        raise ValueError("No calibration wall activity")
    # Choose the closest calibratable game count, with ties going to fewer entries.
    levels=np.r_[-np.inf,distinct]
    counts=np.r_[n.sum(),n.sum()-np.cumsum(n)]
    rank=np.lexsort((counts,np.abs(counts-target)))[0]
    chosen=levels[rank]
    assert (maximum>chosen).sum()==counts[rank]
    return dict(cutoff=float(chosen),gated_games=target,without_gate_games=int(counts[rank]),slots=len(slots),
                original_floor=float(model["active_floor"]))


def run():
    freeze=json.loads((OUT/"freeze.json").read_text())
    for name in ["admission_all.joblib","manager_full.joblib"]:
        assert digest(OUT/name)==freeze["sha"][name]
    model=joblib.load(OUT/"admission_all.joblib")
    mgr=joblib.load(OUT/"manager_full.joblib")
    calibration=calibrate([s for y in CAL for s in state.load_year(y)],model)
    (OUT/"gate_control_calibration.json").write_text(json.dumps(calibration,indent=2))
    books=[]
    for y in CHECK:
        slots=state.load_year(y)
        if y==2026:
            keep=set.union(*cohorts(pd.Series([],dtype=str)).values())
            slots=[s for s in slots if pd.Timestamp(s["episode_id"],unit="m",tz="UTC").strftime("%Y-%m-%d") in keep]
        a,e=admission._scores(slots,model)
        first_on,onset=admission._gates(a,*admission._masks(slots),model["activity_floor"])
        scheduled=admission._choose(first_on,onset,e,model["active_floor"])[1]
        valid=offers(slots)
        no_gate=first(valid&(e>calibration["cutoff"]))
        mech=first(valid)
        for i,s in enumerate(slots):
            cache={}
            for name,t in [("gated",scheduled[i]),("ungated",no_gate[i]),("first_touch",mech[i])]:
                if t not in cache:
                    cache[t]=manager.replay(s,int(t),mgr)
                r=cache[t]
                books.append(dict(episode_id=s["episode_id"],role=name,start=int(t),net=r["net"],n=r["n"],unknown=r["unknown"]))
    book=pd.DataFrame(books)
    book["date"]=pd.to_datetime(book.episode_id,unit="m",utc=True).dt.strftime("%Y-%m-%d")
    book.to_parquet(OUT/"gate_control_slots.parquet",index=False)
    metrics=[]
    for name,dates in cohorts(book.date).items():
        ss=book.loc[book.date.isin(dates)]
        gated=ss[ss.role=="gated"].set_index("episode_id")
        for role,part in ss.groupby("role"):
            p=part.set_index("episode_id").reindex(gated.index)
            common=p.unknown.eq(0)&gated.unknown.eq(0)
            delta=(gated.net[common]-p.net[common]).groupby(p.date[common]).sum().reindex(sorted(dates),fill_value=0)
            lo,hi=date_interval(delta)
            metrics.append(dict(cohort=name,role=role,starts=int(p.start.ge(0).sum()),trades_known=int(p.loc[~p.unknown.astype(bool),"n"].sum()),
                                unknown=int(p.unknown.sum()),known_net=p.net.sum(),paired_missing=int((~common).sum()),
                                identical_start=int((p.start.eq(gated.start)&p.start.ge(0)).sum()),gated_minus_role=delta.sum(),
                                lo=lo,hi=hi))
    pd.DataFrame(metrics).to_csv(OUT/"gate_control.csv",index=False)
    print(calibration)
    print(pd.DataFrame(metrics).query("role=='ungated'").to_string(index=False))

if __name__=="__main__":
    run()
