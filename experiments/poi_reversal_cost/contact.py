"""Execute the literal midpoint-revisit hypothesis at the first observable contact."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numba import njit
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from .build import OUT,PARENT
from .report import summarize


@njit(nogil=True)
def exit_contact(data,signal,deadline,side,center,cap):
    raw,t,b,a,seg=data
    i=index_at(raw,t,seg,signal)
    fill=signal+LAT
    j=index_at(raw,t,seg,fill)
    if min(i,j)<0 or seg[i]!=seg[j]:
        return np.nan,-1,-1
    paid=(a[j] if side>0 else b[j])/10.
    trigger=deadline
    status=0
    for k in range(i,np.searchsorted(t,deadline,"left")):
        if seg[k]!=seg[j]:
            return np.nan,-1,-1
        z=side*((a[k]+b[k])/20.-center)
        stamp=max(t[k],signal)
        if k>=j and side*((b[k] if side>0 else a[k])/10.-paid)<=-cap+1e-8:
            trigger,status=max(stamp,fill),2
            break
        if abs(z)<=.5+1e-8:
            trigger=max(stamp,fill)
            status=1
            break
    end=trigger+LAT
    ix=index_at(raw,t,seg,end)
    if ix<j or seg[ix]!=seg[j]:
        return np.nan,-1,-1
    return side*((b[ix] if side>0 else a[ix])/10.-paid),end,status


def one_day(g):
    data=tape(g.day.iloc[0])
    rows=[]
    for r in g.itertuples():
        for cap in (2,4,8,np.inf):
            cash,end,status=exit_contact(data,r.signal,r.deadline_ns,r.side,r.center,cap)
            rows.append(dict(id=r.id,day=r.day,split=r.split,radius=r.radius,mode=r.mode,
                signal=r.signal,cap=cap,pnl=cash,end=end,status=status,eventual=r.return_status))
    return rows


def run():
    f=pd.read_parquet(OUT/"signals.parquet").query("bank=='clock'")
    f=f[((f.radius==2)&(f["mode"]=="depth"))|((f.radius>=4)&(f["mode"]=="turn2"))]
    events=pd.read_parquet(PARENT/"events.parquet",columns=["event_id","deadline_ns","center","return_status"])
    f=f.merge(events,left_on="id",right_on="event_id",validate="many_to_one")
    with ThreadPoolExecutor(3) as pool:
        rows=[r for block in pool.map(one_day,(p for _,p in f.groupby("day"))) for r in block]
    deals=pd.DataFrame(rows)
    deals.to_parquet(OUT/"contact_orders.parquet",index=False)
    cal=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    scores=[];parts=[]
    for (split,radius,mode,cap),p in deals.groupby(["split","radius","mode","cap"]):
        stat,led,_=summarize(p,cal.loc[cal.split==split,"day"])
        scores.append(dict(split=split,radius=radius,mode=mode,cap=cap,**stat))
        for status,h in led.groupby("eventual"):
            parts.append(dict(split=split,radius=radius,mode=mode,cap=cap,eventual=status,n=len(h),
                known=h.pnl.count(),cash=h.pnl.sum(),mean=h.pnl.mean(),win=(h.pnl>0).sum(),worst=h.pnl.min(),
                touched=h.status.eq(1).sum(),stops=h.status.eq(2).sum()))
    pd.DataFrame(scores).to_csv(OUT/"contact_accounts.csv",index=False)
    pd.DataFrame(parts).to_csv(OUT/"contact_components.csv",index=False)


if __name__=="__main__":
    run()
