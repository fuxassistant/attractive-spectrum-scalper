"""Re-estimate remaining revisit odds at the first executable drawdown landmark."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from .build import OUT,PARENT
from .contact import exit_contact
from .report import summarize


def observe(g):
    data=tape(g.day.iloc[0])
    raw,t,b,a,seg=data
    rows=[]
    for r in g.itertuples():
        fill=r.depart_ns+LAT
        j=index_at(raw,t,seg,fill)
        start=index_at(raw,t,seg,r.depart_ns)
        if j<0 or start<0 or seg[j]!=seg[start] or fill>=r.observed_until:
            continue
        end=np.searchsorted(t,r.observed_until,"left")
        side=-r.depart_side
        paid=(a[j] if side>0 else b[j])/10.
        loss=-side*((b[j:end] if side>0 else a[j:end])/10.-paid)
        for cap in (1,2,4,8,12,20):
            crossed=np.flatnonzero((loss>=cap-1e-8)&(seg[j:end]==seg[j]))
            if not len(crossed):
                break
            stamp=max(fill,t[j+crossed[0]])
            if stamp+LAT>=r.deadline_ns:
                continue
            pnl,out,_=exit_contact(data,stamp,r.deadline_ns,side,r.center,np.inf)
            rows.append(dict(split=r.split,day=r.day,id=r.event_id,signal=stamp,adverse=cap,
                status=r.clock_result,pnl=pnl,end=out))
    return rows


def run():
    events=pd.read_parquet(PARENT/"events.parquet").query("bank=='clock'")
    dist=pd.read_parquet(PARENT/"distances.parquet").query("bank=='clock' and radius==2")
    f=events.merge(dist[["event_id","observed_until","clock_result"]],on="event_id",validate="one_to_one")
    with ThreadPoolExecutor(3) as pool:
        rows=[r for block in pool.map(observe,(g for _,g in f.groupby("day"))) for r in block]
    d=pd.DataFrame(rows)
    cal=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    scores=[]
    for (split,cap),g in d.groupby(["split","adverse"]):
        known=g.status.ne("UNKNOWN")
        yes=g.status.eq("RETURN").sum()
        stat,_,_=summarize(g,cal.loc[cal.split.eq(split),"day"])
        scores.append(dict(split=split,adverse=cap,measured=known.sum(),unknown_return=(~known).sum(),
            returned=yes,no_return=g.status.eq("NO_RETURN").sum(),probability=yes/known.sum(),**stat))
    pd.DataFrame(scores).to_csv(OUT/"after_adverse.csv",index=False)


if __name__=="__main__":
    run()
