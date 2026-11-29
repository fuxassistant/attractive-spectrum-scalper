"""Publish a new price zone at an already observed stall and replay its first departure."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from experiments.poi_return_trend.path_replay import trace
from .build import OUT,PARENT
from .contact import exit_contact
from .replay import detect
from .report import summarize


def dwell(t,mid,first,last,now):
    """Most time in a half-dollar bin; ties take the lower center."""
    edges=np.r_[np.maximum(t[first:last+1],now-30*NS),now]
    bins=np.floor(mid[first:last+1]*2+.5).astype(np.int64)
    weights=np.bincount(bins-bins.min(),weights=np.diff(edges)/NS)
    return (bins.min()+weights.argmax())/2,weights.max()/30


def scan(group):
    data=tape(group.day.iloc[0])
    raw,t,b,a,seg=data
    mid=(b+a)/20.
    proposals=[]
    for r in group.itertuples():
        i=index_at(raw,t,seg,r.signal-30*NS)
        j=index_at(raw,t,seg,r.signal)
        if min(i,j)<0 or seg[i]!=seg[j]:
            continue
        level,share=dwell(t,mid,i,j,r.signal)
        stop=t.searchsorted(r.deadline_ns)
        for kind,center in (("dwell",level),("last",np.floor(mid[j]*2+.5)/2)):
            if abs(center-mid[j])>.5+1e-8 or abs(center-r.center)<=1.:
                continue
            path=mid[j:stop]-center
            away=np.flatnonzero(abs(path)>=2.-1e-8)
            if not len(away) or seg[j+away[0]]!=seg[j]:
                continue
            k=j+away[0]
            sign=int(np.sign(mid[k]-center))
            depth,terminal,status=trace(raw,t,mid,seg,t[k],sign,center,r.deadline_ns)
            for mode in ("depart2","turn_at4"):
                index=k
                if mode=="turn_at4":
                    ix,*_=detect(t[k:stop],sign*(mid[k:stop]-center),seg[k:stop],0,stop-k,t[k],4.)
                    if ix[2]<0: continue
                    index=k+ix[2]
                stamp=t[index]
                if stamp+LAT>=r.deadline_ns: continue
                pnl,end,_=exit_contact(data,stamp,r.deadline_ns,-sign,center,4.)
                proposals.append(dict(id=r.id+"_new",day=r.day,split=r.split,kind=kind,mode=mode,
                    signal=stamp,end=end,pnl=pnl,returned=(float(status) if status>=0 else np.nan),
                    dwell_share=share,separation=abs(center-r.center)))
    return proposals


def run():
    f=pd.read_parquet(OUT/"signals.parquet").query("bank=='clock' and radius==4 and mode=='stall'")
    events=pd.read_parquet(PARENT/"events.parquet",columns=["event_id","deadline_ns","center"])
    f=f.merge(events,left_on="id",right_on="event_id",validate="one_to_one")
    with ThreadPoolExecutor(3) as pool:
        rows=[r for batch in pool.map(scan,(g for _,g in f.groupby("day"))) for r in batch]
    extra=pd.DataFrame(rows)
    cal=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    p=pd.read_parquet(OUT/"predictions.parquet").query("model=='geometry'")
    cut=p.loc[p.split=="train","prob"].quantile(.75)
    base=pd.read_parquet(OUT/"contact_orders.parquet").query("radius==4 and cap==4")
    base=base[base.id.isin(p.loc[p.prob>=cut,"id"])]
    result=[]
    for (split,kind,mode),g in extra.groupby(["split","kind","mode"]):
        days=cal.loc[cal.split==split,"day"]
        orig=base[base.split==split]
        for policy,signals in (("base",orig),("extra",g),("together",pd.concat([orig,g],ignore_index=True))):
            stat,led,daily=summarize(signals,days)
            result.append(dict(split=split,kind=kind,mode=mode,policy=policy,stalls=(f.split==split).sum(),
                extra_origins=len(g),known_returns=g.returned.count(),revisits=g.returned.sum(),
                two_days=(daily.attempts>=2).sum(),**stat))
    pd.DataFrame(result).to_csv(OUT/"new_stall_zones.csv",index=False)


if __name__=="__main__":
    run()
