"""Two completed failed approaches before touch, confirmed by half-dollar swings."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from .study import BASE, MIN, OUT, book, week_interval


@njit(cache=True,nogil=True)
def attempts(distance):
    """Distance ahead of this face in twentieths. A visit or crossing resets history."""
    count = mode = 0
    low = high = -1
    last = previous = np.nan
    for d in distance:
        if d <= 10:
            count = mode = 0
            low = high = -1
            last = previous = np.nan
            continue
        if high < 0:
            low = high = d
        if mode == 0:
            high = max(high,d)
            if high-d >= 10:
                mode,low = 1,d
        elif mode == 1:
            low = min(low,d)
            if d-low >= 10:
                if low<=80:
                    previous,last = last,low/20.
                    count += 1
                mode,high = 0,d
    return count,previous,last


def day_run(g):
    raw,t,b,a,seg = tape(g.day.iloc[0])
    mid = b+a
    rows = []
    for r in g.itertuples():
        start = max(int(r.origin_ns),r.ns-5*MIN)
        i = index_at(raw,t,seg,start)
        j = index_at(raw,t,seg,r.ns)
        if i<0 or j<i or seg[j]!=seg[i]:
            continue
        count,prev,last = attempts(r.side*(round(r.center*20)-mid[i:j]))
        rows.append((r.id,count,prev,last))
    return rows


def run():
    f=pd.read_parquet(OUT/"known_states.parquet")
    origins=pd.read_parquet(BASE/"events.parquet",columns=["event_id","origin_ns"])
    g=f[f.stage=="touch"].merge(origins,left_on="origin",right_on="event_id",validate="many_to_one")
    leaves=f[f.stage=="leave"][["origin","n","side"]].rename(columns={"side":"later_direction"})
    g=g.merge(leaves,on=["origin","n"],how="left",validate="one_to_one")
    with ThreadPoolExecutor(3) as pool:
        rows=[r for block in pool.map(day_run,(p for _,p in g.groupby("day"))) for r in block]
    pressure=pd.DataFrame(rows,columns=["id","attempts","previous","latest"])
    g=g.merge(pressure,on="id",how="left",validate="one_to_one")
    g["passage"]=(g.side==g.later_direction).where(g.later_direction.notna()).astype(float)
    diff=g.latest-g.previous
    g["geometry"]=np.select([diff<=-.25,diff>=.25,diff.notna()],["closer","further","flat"],"insufficient")
    pressure.to_parquet(OUT/"approach_swings.parquet",index=False)
    dates=pd.read_csv(OUT/"sessions.csv")
    scores=[]
    for (split,pattern),group in g.groupby(["split","geometry"]):
        calendar=dates.loc[dates.split==split,"day"]
        for action in ("fade","push"):
            led=book(group,np.full(len(group),action,dtype=object))
            daily=led.groupby("day").pnl.agg(["size","count","sum"]).reindex(calendar,fill_value=0)
            cash=daily["sum"].where(daily["count"]==daily["size"])
            lo,hi,_=week_interval(cash)
            scores.append(dict(split=split,pattern=pattern,action=action,touches=len(group),resolved=group.passage.count(),
                pass_rate=group.passage.mean(),opens=len(led),complete=cash.count(),known_cash=cash.sum(),
                net=cash.sum(min_count=len(calendar)),lo=lo,hi=hi))
    pd.DataFrame(scores).to_csv(OUT/"approach_swings.csv",index=False)


if __name__=="__main__":
    run()
