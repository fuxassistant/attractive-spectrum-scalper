"""Repeat the prior four-dollar departure plus one-brick reversal at every visit."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.poi_return_trend.delayed_entry import search
from experiments.landmark_level_routes.paths import index_at,LAT
from experiments.adaptive_poi_route.replay import evaluate_arm
from .study import OUT,BASE,book,week_interval


@njit(cache=True,nogil=True)
def next_four(raw,t,mid,seg,stamp,deadline,side,center):
    i=index_at(raw,t,seg,stamp)
    for j in range(i,np.searchsorted(t,deadline,"left")):
        if seg[j]!=seg[i]: break
        z=side*(mid[j]-center)
        if z<=.5+1e-8: break
        if z>=4.-1e-8: return max(stamp,t[j])
    return -1


def day_run(g):
    data=tape(g.day.iloc[0]); raw,t,b,a,seg=data
    mid=(a+b)/20.
    rows=[]
    for r in g.itertuples():
        start=next_four(raw,t,mid,seg,r.ns,r.deadline,r.side,r.center)
        if start<0 or start+LAT>=r.deadline: continue
        direction=-r.side; lip=r.center-direction*.5
        base=evaluate_arm(data,start,direction,r.deadline,target=lip)
        sig,_=search(*data,start,r.deadline,direction,round(lip*20),20,1,True)
        if sig>=0 and sig+LAT<r.deadline:
            out=evaluate_arm(data,sig,direction,r.deadline,target=lip,stop=base["stop_px"])
            cash,end=out["pnl"],out["exit_ns"]
        else:
            sig,cash,end=-1,0.,-1
        rows.append(dict(id=r.id,origin=r.origin,stage="leave",n=r.n,day=r.day,split=r.split,
            phase=r.phase,ns=start,fade=base["pnl"],fade_end=base["exit_ns"],delay_sig=sig,delay=cash,delay_end=end))
    return rows


def run():
    f=pd.read_parquet(OUT/"episodes.parquet").query("stage=='leave'")
    with ThreadPoolExecutor(3) as pool:
        rows=[row for block in pool.map(day_run,(g for _,g in f.groupby("day"))) for row in block]
    data=pd.DataFrame(rows)
    data.to_parquet(OUT/"repeated_four.parquet",index=False)
    days=pd.read_csv(OUT/"sessions.csv")
    tracks=[]; scores=[]
    for split,p in data.groupby("split"):
        dates=days.loc[days.split==split,"day"]
        for arm in ("fade","delay"):
            first=None
            for scope,g in [("first",p[p.n==1]),("all",p),("repeats_only",p[p.n>1])]:
                led=book(g,np.full(len(g),arm,dtype=object))
                daily=led.groupby("day").pnl.agg(["size","count","sum"]).reindex(dates,fill_value=0)
                net=daily["sum"].where(daily["count"]==daily["size"])
                if first is None: first=net
                delta=(net-first).dropna()
                lo,hi,_=week_interval(delta)
                scores.append(dict(split=split,scope=scope,arm=arm,signals=len(g),opens=len(led),days=len(dates),
                    known_days=net.count(),opens_per_day=len(led)/len(dates),net=net.sum(min_count=len(dates)),
                    known_cash=net.sum(),diff_to_first=delta.sum(),diff_days=len(delta),diff_lo=lo,diff_hi=hi))
                tracks.append(pd.DataFrame(dict(split=split,scope=scope,arm=arm,day=dates.to_numpy(),net=net.to_numpy(),
                    opens=daily["size"].to_numpy())))
    scores=pd.DataFrame(scores)
    old=pd.read_csv(BASE/"delayed_entry_scores.csv").query("radius==4 and arm=='reverse_1_old'").set_index("split")
    first=scores.query("scope=='first' and arm=='delay'").set_index("split").loc[old.index]
    np.testing.assert_allclose(first.known_cash,old.settled)
    np.testing.assert_array_equal(first.opens,old.orders)
    scores.to_csv(OUT/"four_accounts.csv",index=False)
    pd.concat(tracks).to_csv(OUT/"four_daily.csv",index=False)


if __name__=="__main__":
    run()
