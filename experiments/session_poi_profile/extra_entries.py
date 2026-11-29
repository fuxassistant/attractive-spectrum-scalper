"""Keep first opportunities and admit additional visits using only information known at entry."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT, NS, index_at
from .study import OUT, book, design, ridge, week_interval


def snapshot(g):
    raw,t,b,a,seg=tape(g.day.iloc[0])
    rows=[]
    for r in g.itertuples():
        k=index_at(raw,t,seg,r.ns+LAT)
        j=index_at(raw,t,seg,r.delay_sig)
        assert k>=0 and j>=k and seg[j]==seg[k] and r.ns+LAT<=r.delay_sig
        side=-r.side
        current=(a[j] if side>0 else b[j])/10.
        reference=(a[k] if side>0 else b[k])/10.
        target=r.center-side*.5
        stop=reference-side*2.
        rows.append(dict(id=r.id,delay_seconds=(r.delay_sig-r.ns)/NS,
            current_spread=(a[j]-b[j])/10.,distance_to_stop=side*(current-stop),
            distance_to_target=side*(target-current),spread_change=((a[j]-b[j])-(a[k]-b[k]))/10.))
    return rows


def run():
    four=pd.read_parquet(OUT/"repeated_four.parquet").query("delay_sig>=0").reset_index(drop=True)
    initial=pd.read_parquet(OUT/"known_states.parquet").set_index("id").loc[four.id].reset_index()
    four["center"]=initial.center
    four["side"]=initial.side
    with ThreadPoolExecutor(3) as pool:
        rows=[r for block in pool.map(snapshot,(g for _,g in four.groupby("day"))) for r in block]
    snap=pd.DataFrame(rows).set_index("id").loc[four.id].reset_index(drop=True)
    train=(four.split=="train")&(four.n>1)
    # All queried inputs are available by signal time, before its 100 ms transit.
    x=design(initial,"full").join(snap)
    pred=ridge(x,four.delay,train)
    relative=four.n>1
    masks={"first":~relative,"all":np.ones(len(four),bool),
           "first_plus_selected":~relative | (pred>0),"selected_repeats":relative & (pred>0)}
    calendar=pd.read_csv(OUT/"sessions.csv")
    rows=[]
    for split,g in four.groupby("split"):
        dates=calendar.loc[calendar.split==split,"day"]
        for name,mask in masks.items():
            part=g.loc[mask[g.index]]
            led=book(part,np.full(len(part),"delay",dtype=object))
            daily=led.groupby("day").pnl.agg(["size","count","sum"]).reindex(dates,fill_value=0)
            net=daily["sum"].where(daily["size"]==daily["count"])
            if name=="first":
                base=net
            delta=(net-base).dropna()
            lo,hi,_=week_interval(delta)
            rows.append(dict(split=split,policy=name,orders=len(led),days=net.count(),net=net.sum(min_count=len(dates)),
                settled=net.sum(),paired=len(delta),delta=delta.sum(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"extra_entries.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
