"""Same delayed four-dollar entries, move to breakeven at one actual initial risk."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.brick_risk_player.build import tape
from .study import OUT,book,week_interval


def day_run(g):
    data=tape(g.day.iloc[0])
    rows=[]
    for r in g.itertuples():
        side=-r.side
        target=r.center-.5*side
        initial=evaluate_arm(data,r.ns,side,r.deadline,target=target)
        rec=dict(id=r.id,day=r.day,split=r.split,n=r.n,phase=r.phase,ns=r.delay_sig,
                 fixed=r.delay,fixed_end=r.delay_end)
        for name,goal in [("to_poi",target),("runner",None)]:
            for gap in (1,2):
                out=evaluate_arm(data,r.delay_sig,side,r.deadline,target=goal,stop=initial["stop_px"],
                                 take_distance=np.inf,trail_gap=float(gap))
                arm=f"{name}{gap}"
                rec[arm],rec[arm+"_end"]=out["pnl"],out["exit_ns"]
        rows.append(rec)
    return rows


def run():
    f=pd.read_parquet(OUT/"repeated_four.parquet").query("delay_sig>=0")
    f=f.merge(pd.read_parquet(OUT/"episodes.parquet")[["id","center","side","deadline"]],on="id",validate="one_to_one")
    with ThreadPoolExecutor(3) as pool:
        rows=[r for block in pool.map(day_run,(g for _,g in f.groupby("day"))) for r in block]
    cases=pd.DataFrame(rows)
    dates=pd.read_csv(OUT/"sessions.csv")
    scores=[]
    for split,g in cases.groupby("split"):
        days=dates.loc[dates.split==split,"day"]
        for scope,part in [("first",g[g.n==1]),("all",g)]:
            fixed=book(part,np.full(len(part),"fixed",dtype=object))
            fixed_by_id=fixed.set_index("id").pnl
            for arm in ("fixed","to_poi1","to_poi2","runner1","runner2"):
                paired=part.set_index("id").loc[fixed_by_id.index,arm]-fixed_by_id
                led=book(part,np.full(len(part),arm,dtype=object))
                daily=led.groupby("day").pnl.agg(["sum","size","count"]).reindex(days,fill_value=0)
                net=daily["sum"].where(daily["size"]==daily["count"])
                if arm=="fixed":
                    reference=net
                delta=(net-reference).dropna()
                lo,hi,_=week_interval(delta)
                scores.append(dict(split=split,scope=scope,policy=arm,same_entries=paired.count(),same_entry_delta=paired.sum(),
                    orders=len(led),known_days=net.count(),known_cash=net.sum(),net=net.sum(min_count=len(days)),
                    comparable=len(delta),difference=delta.sum(),lo=lo,hi=hi))
    pd.DataFrame(scores).to_csv(OUT/"trailing_four.csv",index=False)


if __name__=="__main__":
    run()
