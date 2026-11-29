"""Mirror tests at a stall, trailing before the POI, and adding at confirmed bricks."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numba import njit

from experiments.adaptive_poi_route.replay import evaluate_arm
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from .build import OUT,PARENT
from .report import summarize


@njit(nogil=True)
def first_move(deltas,segments,barrier,supported):
    for j,v in enumerate(deltas):
        if segments[j]!=segments[0]:
            return -2
        if v>=barrier-1e-8:
            return 1
        if v<=-barrier+1e-8:
            return -1
    return 0 if supported else -2


def evaluate_day(g):
    data=tape(g.day.iloc[0])
    raw,t,b,a,seg=data
    mid=(a+b)/20.
    outcomes=[]
    for r in g.itertuples():
        i=index_at(raw,t,seg,r.signal)
        j=index_at(raw,t,seg,r.deadline_ns-1)
        end=t.searchsorted(r.deadline_ns)
        delta=r.side*(mid[i:end]-mid[i])
        move=first_move(delta,seg[i:end],2.,j>=i and seg[j]==seg[i])
        stop=r.center-r.side*(r.peak+.5)
        early=evaluate_arm(data,r.signal,r.side,r.deadline_ns,take_distance=np.inf,stop=stop,trail_gap=2.)
        rec=dict(id=r.id,day=r.day,split=r.split,radius=r.radius,mode=r.mode,signal=r.signal,first_move=move,
                 early=early["pnl"],early_end=early["exit_ns"])
        for name,side in (("toward",r.side),("away",-r.side)):
            v=evaluate_arm(data,r.signal,side,r.deadline_ns,take_distance=2.,stop_distance=2.)
            rec[name],rec[name+"_end"]=v["pnl"],v["exit_ns"]
        outcomes.append(rec)
    return outcomes


def stage(f,dates):
    scores=[]
    for radius in (4,8):
        part=f[f.radius.eq(radius)]
        for start,others in (("depth",["turn1","turn2"]),("turn1",["turn2"])):
            origin=part[part["mode"]==start].set_index("id").copy()
            ready=origin.signal+LAT
            cash=origin.common.copy()
            legs=np.ones(len(origin),dtype=int)
            for k,name in enumerate(others,1):
                add=part[part["mode"]==name].set_index("id").astype({"signal":"Int64"}).reindex(origin.index)
                # The trigger precedes the exit request, hence the pending order fills first.
                use=((add.signal>=ready)&(add.signal<origin.common_trigger)&(legs==k)).fillna(False).astype(bool)
                exit_px=origin.buy_or_sell+origin.side*origin.common
                cash.loc[use]+=2**k*origin.side[use]*(exit_px[use]-add.buy_or_sell[use])
                ready=ready.where(~use,add.signal.fillna(0).astype("int64")+LAT)
                legs[use.to_numpy()]+=1
            origin=origin.assign(legs=legs,staged=cash).reset_index()
            for split,p in origin.groupby("split"):
                for arm in ("common","staged"):
                    stat,ledger,_=summarize(p.assign(pnl=p[arm],end=p.common_end),dates[split])
                    scores.append(dict(radius=radius,start=start,split=split,arm=arm,added=(ledger.legs>1).sum(),
                                      max_legs=1+len(others),**stat))
    pd.DataFrame(scores).to_csv(OUT/"staged_accounts.csv",index=False)


def run():
    cal=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    dates={s:p.day for s,p in cal.groupby("split")}
    f=pd.read_parquet(OUT/"signals.parquet").query("bank=='clock' and radius>=4")
    stage(f,dates)
    events=pd.read_parquet(PARENT/"events.parquet",columns=["event_id","deadline_ns","center"])
    f=f[f["mode"].isin(["turn2","stall","restart"])].merge(events,left_on="id",right_on="event_id",validate="many_to_one")
    with ThreadPoolExecutor(3) as pool:
        rows=[r for block in pool.map(evaluate_day,(p for _,p in f.groupby("day"))) for r in block]
    out=pd.DataFrame(rows)
    out.to_parquet(OUT/"branches.parquet",index=False)
    scores=[]
    for (split,radius,mode),p in out.groupby(["split","radius","mode"]):
        for arm in ("toward","away","early"):
            st,_,_=summarize(p.assign(pnl=p[arm],end=p[arm+"_end"]),dates[split])
            known=p.first_move.isin([-1,1])
            scores.append(dict(split=split,radius=radius,mode=mode,arm=arm,geometry_known=known.sum(),
                first_toward=p.loc[known,"first_move"].eq(1).mean(),neither=p.first_move.eq(0).sum(),
                censored=p.first_move.eq(-2).sum(),**st))
    pd.DataFrame(scores).to_csv(OUT/"branch_accounts.csv",index=False)


if __name__=="__main__":
    run()
