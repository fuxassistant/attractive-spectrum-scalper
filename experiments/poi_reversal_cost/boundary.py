"""Lock some executable gain at midpoint contact and leave the remainder of the move open."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from .build import OUT,PARENT
from .contact import exit_contact
from .report import summarize,account,week_interval


@njit(nogil=True)
def protected_exit(data,signal,deadline,side,center,gap):
    cash,end,status=exit_contact(data,signal,deadline,side,center,4.)
    return after_contact(data,signal,deadline,side,gap,cash,end,status)


@njit(nogil=True)
def after_contact(data,signal,deadline,side,gap,cash,end,status):
    if status!=1:
        return cash,end
    raw,t,b,a,seg=data
    entry=index_at(raw,t,seg,signal+LAT)
    # The shared contact exit requires a supported quote 100 ms later. If that
    # interval is lost, holding through it also leaves the trade unknown.
    j=index_at(raw,t,seg,end-LAT)
    paid=(a[entry] if side==1 else b[entry])/10.
    gain=side*((b[j] if side==1 else a[j])/10.-paid)
    if gain<=0:
        return cash,end
    barrier=max(.5*gain,gain-gap)
    trigger=deadline
    for k in range(j+1,np.searchsorted(t,deadline)):
        if seg[k]!=seg[j]:
            return np.nan,-1
        gain=side*((b[k] if side==1 else a[k])/10.-paid)
        if gain<=barrier+1e-8:
            trigger=t[k]
            break
        barrier=max(barrier,gain-gap)
    ix=index_at(raw,t,seg,trigger+LAT)
    if ix<j or seg[ix]!=seg[j]:
        return np.nan,-1
    return side*((b[ix] if side==1 else a[ix])/10.-paid),trigger+LAT


def scan(g):
    data=tape(g.day.iloc[0])
    rows=[]
    for r in g.itertuples():
        for gap in (.5,1.):
            pnl,end=after_contact(data,r.signal,r.deadline_ns,r.side,gap,r.pnl,r.end,r.status)
            rows.append(dict(id=r.id,cap=r.cap,gap=gap,pnl=pnl,end=end))
    return rows


def run():
    f=pd.read_parquet(OUT/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'")
    p=pd.read_parquet(OUT/"predictions.parquet").query("model=='geometry'")[["id","prob"]]
    f=f.merge(p,on="id",validate="one_to_one")
    ev=pd.read_parquet(PARENT/"events.parquet",columns=["event_id","deadline_ns","center"])
    f=f.merge(ev,left_on="id",right_on="event_id",validate="one_to_one")
    marks=pd.read_parquet(OUT/"contact_orders.parquet").query("radius==4 and (cap==4 or cap>20)")
    f=f.merge(marks[["id","cap","pnl","end","status"]],on="id",validate="one_to_many")
    with ThreadPoolExecutor(3) as pool:
        rows=[r for batch in pool.map(scan,(g for _,g in f.groupby("day"))) for r in batch]
    trailing=pd.DataFrame(rows)
    dates=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    scores=[];parts=[]
    for q in (.75,.5,.25,0):
        cutoff=f.loc[f.split=="train","prob"].quantile(q) if q else -np.inf
        for (split,cap),g in f[f.prob>=cutoff].groupby(["split","cap"]):
            days=dates.loc[dates.split==split,"day"]
            base=account(g)
            reference=None
            for gap in (0,.5,1.):
                x=g if gap==0 else g.drop(columns=["pnl","end"]).merge(trailing[trailing.gap==gap],on=["id","cap"],validate="one_to_one")
                st,led,daily=summarize(x,days)
                if reference is None: reference=daily.net
                delta=(daily.net-reference).dropna()
                lo,hi,_=week_interval(delta)
                same=x.set_index("id").loc[base.id,"pnl"].to_numpy()-base.pnl.to_numpy()
                scores.append(dict(split=split,quantile=q,cap=cap,gap=gap,two_days=(daily.attempts>=2).sum(),
                    three_days=(daily.attempts>=3).sum(),paired_delta=delta.sum(),paired_days=len(delta),
                    delta_lo=lo,delta_hi=hi,same_entries=np.isfinite(same).sum(),same_entry_delta=np.nansum(same),**st))
                if gap==0:
                    for key in ("kind","clock"):
                        for v,h in led.groupby(key):
                            parts.append(dict(quantile=q,split=split,cap=cap,group=key,value=v,n=len(h),net=h.pnl.sum(),
                                              known=h.pnl.count(),returns=h.returns.mean()))
    pd.DataFrame(scores).to_csv(OUT/"boundary_frequency.csv",index=False)
    pd.DataFrame(parts).to_csv(OUT/"boundary_fragments.csv",index=False)


if __name__=="__main__":
    run()
