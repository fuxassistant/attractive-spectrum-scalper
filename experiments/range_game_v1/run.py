"""Run a chronological factorial comparison with the same bars, costs and trading clock."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from experiments.amplitude_player_v1.account import cohort_dates, date_interval
from . import state, admission, manager

OUT = Path("research_results/range_game_v1")
VARIANTS = ("base","multi","all")
FIT = range(2013,2022)
CAL = (2022,2023)
CHECK = (2024,2025,2026)


def json_write(path,value):
    def native(x):
        if isinstance(x,np.ndarray):
            return x.tolist()
        return x.item()
    path.write_text(json.dumps(value,indent=2,default=native,ensure_ascii=False),encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_day(minute):
    # Sample entire UTC days across nine years independently of prices and outcomes.
    day=int(minute)//1440
    return int.from_bytes(hashlib.sha256(str(day).encode()).digest()[:4],"big")%5<2


def train():
    tic=perf_counter()
    slots=[]
    for year in FIT:
        slots.extend(s for s in state.load_year(year) if fit_day(s["episode_id"]))
    cal=[s for year in CAL for s in state.load_year(year)]
    print("slots",len(slots),len(cal),round(perf_counter()-tic),flush=True)
    timing={}
    for name in VARIANTS:
        t=perf_counter()
        model=admission.fit_admission(slots,cal,variant=name)
        joblib.dump(model,OUT/f"admission_{name}.joblib",compress=2)
        timing["admission_"+name]=perf_counter()-t
        print(name,timing["admission_"+name],flush=True)
    for name,indices in [("full",None),("base",[state.FEATURES.index(k) for k in state.FEATURE_GROUPS["base"]])]:
        t=perf_counter()
        policy=manager.fit_manager(slots,feature_indices=indices)
        joblib.dump(policy,OUT/f"manager_{name}.joblib",compress=2)
        timing["manager_"+name]=perf_counter()-t
        print(name,timing["manager_"+name],flush=True)
    json_write(OUT/"freeze.json",dict(fit=list(FIT),cal=list(CAL),fit_slots=len(slots),cal_slots=len(cal),timing=timing,
          sha={f:digest(OUT/f) for f in [*(f"admission_{k}.joblib" for k in VARIANTS),"manager_full.joblib","manager_base.joblib"]},features=state.FEATURE_GROUPS,
          train_days="sha256(decimal UTC unix day) first four bytes big endian modulo 5 < 2",
          models="base/multi/all admission + fixed full manager; full vs base manager on identical starts",
          additional_costs="0.20/0.80 repricing with decisions frozen",source={f:digest(Path(__file__).with_name(f)) for f in ("state.py","manager.py","admission.py")}))


def cohorts(day):
    sets=cohort_dates()
    sets["q1"]=set(pd.bdate_range("2026-01-01","2026-03-31").strftime("%Y-%m-%d"))
    for y in ("2024","2025"):
        sets[y]=set(day[day.str.startswith(y)])
    sets["aug_10_14"]=set(pd.bdate_range("2026-08-10","2026-08-14").strftime("%Y-%m-%d"))
    return sets


def evaluate():
    from .audit import audit_slot
    frozen=json.loads((OUT/"freeze.json").read_text())
    for name,h in frozen["sha"].items():
        assert digest(OUT/name)==h
    for name,h in frozen["source"].items():
        assert digest(Path(__file__).with_name(name))==h
    policies={name:joblib.load(OUT/f"manager_{name}.joblib") for name in ("full","base")}
    books=[]
    trades=[]
    actions=[]
    diagnostics=[]
    for year in CHECK:
        slots=state.load_year(year)
        if year==2026:
            keep=set.union(*cohorts(pd.Series([],dtype=str)).values())
            slots=[s for s in slots if pd.Timestamp(s["episode_id"],unit="m",tz="UTC").strftime("%Y-%m-%d") in keep]
        for variant in VARIANTS:
            model=joblib.load(OUT/f"admission_{variant}.joblib")
            diag=admission.evaluate_admission(slots,model)
            diagnostics.append(dict(year=year,variant=variant,metrics=diag))
            for active in (False,True):
                activations,starts=admission.decide(slots,model,active=active)
                for i,s in enumerate(slots):
                    modes=[("learned","full")]
                    if variant=="all":
                        modes.extend([("hard","full"),("mechanical","full"),("learned","base")])
                    for mode,mgr in modes:
                        a=int(starts[i])
                        activation=int(activations[i])
                        result=manager.replay(s,a,policies[mgr],mode=mode)
                        audit_slot(s,a,result,mode)
                        role="_".join([variant,"active" if active else "primary",mode,mgr])
                        eid=int(s["episode_id"])
                        row={k:v for k,v in result.items() if np.isscalar(v)}
                        books.append(dict(row,role=role,episode_id=eid,activation=activation,start=a))
                        for tr in result["trades"]:
                            trades.append(dict(tr,role=role,episode_id=eid))
                        if variant=="all" and active and mgr=="full" and mode=="learned":
                            for action in result["actions"]:
                                actions.append(dict(action,episode_id=eid))
            print("replay",year,variant,flush=True)
        del slots
        gc.collect()
    book=pd.DataFrame(books)
    book["date"]=pd.to_datetime(book.episode_id,unit="m",utc=True).dt.strftime("%Y-%m-%d")
    book.to_parquet(OUT/"slots.parquet",index=False)
    pd.DataFrame(trades).to_parquet(OUT/"trades.parquet",index=False)
    pd.DataFrame(actions).to_parquet(OUT/"actions.parquet",index=False)
    json_write(OUT/"diagnostics.json",diagnostics)
    summarize(book)


def summarize(book):
    totals=[]
    pairs=[]
    for label,dates in cohorts(book.date).items():
        sub=book[book.date.isin(dates)]
        rows={r:d.set_index("episode_id").sort_index() for r,d in sub.groupby("role")}
        for role,g in rows.items():
            known=g.unknown.eq(0)
            cash=g.net[known].astype(float)
            n=g.n[known].sum()
            totals.append(dict(cohort=label,role=role,days=g.date.nunique(),slots=len(g),activated=g.activation.ge(0).sum(),
                   started=g.start.ge(0).sum(),known_trades=n,unknown_slots=(~known).sum(),known_net=cash.sum(),
                   avg_per_known_slot=cash.mean(),price020=cash.sum()+.3*n,price080=cash.sum()-.3*n,
                   max_dd=(np.maximum.accumulate(np.r_[0.,cash.cumsum()])-np.r_[0.,cash.cumsum()]).max(),
                   **{k:int(g[k].sum()) for k in ("hold","close","reverse","end")}))
            for ref in ("WAIT","all_active_hard_full","all_active_mechanical_full","base_active_learned_full","multi_active_learned_full","all_active_learned_base"):
                other=rows.get(ref)
                mask=known if other is None else known & other.unknown.eq(0)
                delta=g.net[mask]-(0. if other is None else other.net[mask])
                # Keep idle days on the original schedule in the block bootstrap.
                daily=delta.groupby(g.date[mask]).sum().reindex(sorted(g.date.unique()),fill_value=0.)
                lo,hi=date_interval(daily)
                pairs.append(dict(cohort=label,role=role,reference=ref,common_slots=mask.sum(),missing=(~mask).sum(),
                                  paired_delta=delta.sum(),week_low=lo,week_high=hi))
    pd.DataFrame(totals).to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"pairs.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["train","evaluate","all"])
    stage=ap.parse_args().stage
    OUT.mkdir(exist_ok=True,parents=True)
    if stage!="evaluate":
        train()
    if stage!="train":
        evaluate()

