"""Refit both stages with ex-ante executable wall contacts. Only the signal close can veto."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from . import admission,manager,state
from .audit import audit_slot
from .run import OUT,FIT,CAL,CHECK,fit_day,cohorts,json_write,digest
from experiments.amplitude_player_v1.account import date_interval

DEST=OUT/"guarded"
TOUCH_INDEX=state.FEATURES.index("touch_side")


def guard(slot):
    """Transform this freshly built slot in place; historical crossings remain geometric observations."""
    side=slot["touch"]
    w=slot["upper"]-slot["lower"]
    stop=np.where(side==1,slot["lower"]-.1*w,slot["upper"]+.1*w)
    veto=(side!=0)&(side*(slot["signal_close"]-stop)<=0)
    side[veto]=0
    slot["x"][:,TOUCH_INDEX]=side
    return slot


def train():
    slots=[guard(s) for y in FIT for s in state.load_year(y) if fit_day(s["episode_id"])]
    cal=[guard(s) for y in CAL for s in state.load_year(y)]
    a=admission.fit_admission(slots,cal)
    m=manager.fit_manager(slots)
    joblib.dump(a,DEST/"admission.joblib",compress=2)
    joblib.dump(m,DEST/"manager.joblib",compress=2)
    json_write(DEST/"freeze.json",dict(fit=list(FIT),cal=list(CAL),slots=len(slots),cal_slots=len(cal),
              fit_activity_n=a["train_activity_n"],fit_entry_n=a["train_entry_n"],fit_manager_n=m["training_rows"],
              calibration=a["calibration"],activity_floor=a["activity_floor"],active_floor=a["active_floor"],
              primary_floor=a["primary_floor"] if np.isfinite(a["primary_floor"]) else None,
              sha={p.name:digest(p) for p in DEST.glob("*.joblib")}))
    print("frozen guarded pair",flush=True)


def evaluate():
    import json
    frozen=json.loads((DEST/"freeze.json").read_text())
    for name,sha in frozen["sha"].items():
        assert digest(DEST/name)==sha
    a=joblib.load(DEST/"admission.joblib")
    m=joblib.load(DEST/"manager.joblib")
    original=pd.read_parquet(OUT/"slots.parquet")
    ids=set(original.episode_id)
    rows,trades=[],[]
    for y in CHECK:
        slots=[guard(s) for s in state.load_year(y) if s["episode_id"] in ids]
        for variant,(activation,starts) in admission.both_decisions(slots,a).items():
            for s,active,t in zip(slots,activation,starts):
                for mode in ("learned","hard"):
                    r=manager.replay(s,t,m,mode=mode)
                    audit_slot(s,t,r,mode)
                    eid=s["episode_id"]
                    for tr in r["trades"]:
                        tr=dict(tr)
                        close=s["signal_close"][tr["entry"]]
                        tol=tr["side"]*(close-tr["stop"])
                        assert tol>0
                        gap=tr["side"]*(tr["entry_price"]-tr["stop"])<=0
                        tr.update(signal_close=close,fill_outside=gap,episode_id=eid,variant=variant,mode=mode)
                        trades.append(tr)
                    rows.append(dict(episode_id=eid,variant=variant,mode=mode,start=t,activation=active,
                                     **{k:v for k,v in r.items() if np.isscalar(v)}))
        print("audited",y,flush=True)
    book=pd.DataFrame(rows)
    book["date"]=pd.to_datetime(book.episode_id,unit="m",utc=True).dt.strftime("%Y-%m-%d")
    fills=pd.DataFrame(trades)
    book.to_parquet(DEST/"slots.parquet",index=False)
    fills.to_parquet(DEST/"trades.parquet",index=False)
    summaries=[]
    for label,dates in cohorts(book.date).items():
        for (mode,var),g in book[book.date.isin(dates)].groupby(["mode","variant"]):
            role=f"all_{var}_{mode}_full"
            ref=original[original.role==role].set_index("episode_id").reindex(g.episode_id)
            delta=g.net.to_numpy()-ref.net.to_numpy()
            daily=pd.Series(delta,index=g.date).groupby(level=0).sum()
            lo,hi=date_interval(daily)
            f=fills[(fills["mode"]==mode)&(fills.variant==var)&(fills.episode_id.isin(g.episode_id))]
            summaries.append(dict(cohort=label,role=role,slots=len(g),started=g.start.ge(0).sum(),trades=g.n.sum(),
                                  unknown=g.unknown.sum(),net=g.net.sum(),prior_net=ref.net.sum(),prior_unknown=ref.unknown.sum(),
                                  paired_delta=np.nansum(delta),paired_missing=np.isnan(delta).sum(),week_lo=lo,week_hi=hi,
                                  gap_fills=f.fill_outside.sum(), **{k:g[k].sum() for k in ["hold","close","end","reverse"]}))
    pd.DataFrame(summaries).to_csv(DEST/"summary.csv",index=False)


if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    train()
    evaluate()
