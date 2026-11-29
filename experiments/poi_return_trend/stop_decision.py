"""One optional additional ounce at the original stop, with a fixed outer exit."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from .events import OUT
from experiments.brick_risk_player.build import tape
from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.landmark_level_routes.paths import index_at, LAT


def gated_add(rows, f):
    # Forecast the marginal value of the second ounce conditional on keeping the first.
    meta=f[["event_id","lip_exit_ns","return_ns"]]
    rows=rows.merge(meta,on="event_id",validate="one_to_one")
    stop=rows.lip_exit_ns-LAT
    elapsed=(stop-rows.signal)/1e9
    previous_touch=(rows.return_ns>=0)&(rows.return_ns<=stop)
    cal=rows.added & rows.split.eq("cal")
    cutoff=elapsed[cal].median()
    rows["bucket"]=np.char.add(np.where(previous_touch,"visited","unvisited"),
                              np.where(elapsed<=cutoff,"_fast","_slow"))
    hist=rows[cal].groupby("bucket").add_leg.agg(["count","mean"])
    approved=hist.index[(hist["count"]>=20)&(hist["mean"]>0)]
    use=rows.added & rows.bucket.isin(approved)
    rows["gated_cash"]=rows.hold_cash+rows.add_leg.where(use,0.)
    rows["gated_added"]=use
    hist.assign(speed_cutoff_s=cutoff).to_csv(OUT/"stop_decision_calibration.csv")
    return rows


def replay(group):
    data = tape(group.day.iloc[0])
    raw,t,b,a,seg=data
    records=[]
    for r in group.itertuples():
        result=evaluate_arm(data,r.stamp,r.side,r.deadline_ns,target=r.center-.5*r.side,stop_distance=4.)
        row=dict(event_id=r.event_id,day=r.day,split=r.split,signal=r.stamp,first_cash=r.lip_pnl,
                 first_exit=r.lip_exit_ns,hold_cash=result["pnl"],end=result["exit_ns"],
                 add_cash=result["pnl"],added=False,add_leg=0.,outer_status=result["status"])
        if r.lip_status=="STOP" and (result["trigger_ns"]<0 or r.lip_exit_ns-LAT<result["trigger_ns"]):
            # Triggered order arrives when the old stop would fill, this time on the opening side.
            i=index_at(raw,t,seg,r.lip_exit_ns)
            assert i>=0
            extra_entry=(a[i] if r.side==1 else b[i])/10.
            leg=r.side*(result["exit_px"]-extra_entry)
            row.update(add_cash=result["pnl"]+leg,added=True,add_leg=leg)
        records.append(row)
    return records


def run():
    f=pd.read_parquet(OUT/"management_paths.parquet").query("radius==2 and split in ['cal','test']")
    x=pd.read_parquet(OUT/"events.parquet",columns=["event_id","center","deadline_ns","return_ns"])
    f=f.merge(x,on="event_id",validate="one_to_one")
    if f.lip_pnl.isna().any():
        raise ValueError("missing original stop decision in this panel")
    with ThreadPoolExecutor(3) as pool:
        s=pd.DataFrame([v for block in pool.map(replay,(g for _,g in f.groupby("day"))) for v in block])
    summarize(s,f)


def summarize(s,f):
    s=gated_add(s,f)
    s.to_parquet(OUT/"stop_decisions.parquet",index=False)
    rows=[]
    for split,part in s.groupby("split"):
        for policy,exit_col,cash_col,risk in [("stop2","first_exit","first_cash",2),("hold4","end","hold_cash",4),
                                               ("add_once","end","add_cash",6),("conditional_add","end","gated_cash",6)]:
            ledger=[]
            for day,g in part.groupby("day"):
                busy=-1
                for r in g.sort_values(["signal","event_id"]).itertuples():
                    if r.signal<busy:
                        continue
                    cash=getattr(r,cash_col)
                    busy=getattr(r,exit_col) if np.isfinite(cash) else np.iinfo(np.int64).max
                    used=r.added if policy=="add_once" else (policy=="conditional_add" and r.gated_added)
                    ledger.append((cash,used,r.add_leg))
            book=pd.DataFrame(ledger,columns=["cash","added","extra"])
            rows.append(dict(split=split,policy=policy,opens=len(book),adds=int(book.added.sum()),
                             unknown=book.cash.isna().sum(),settled_cash=book.cash.sum(),
                             normalized_to_2=book.cash.sum()*2/risk,
                             extra_net=book.loc[book.added,"extra"].sum()))
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/"stop_decision_scores.csv",index=False)
    print(scores.to_string(index=False))


if __name__=="__main__":
    run()
