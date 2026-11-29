"""Bounded adverse/favourable add-on with a shared exit and funding-matched controls."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import NS,LAT,index_at
from experiments.poi_reversal_cost.contact import exit_contact
from experiments.poi_reversal_cost.report import account
from experiments.adaptive_poi_route.learn import daily_results
from .day_budget import universe
from .weekly import OUT,scores


def first(mask):
    found=np.flatnonzero(mask)
    return int(found[0]) if len(found) else -1


def outcome(data,r,cap,variant):
    raw,t,b,a,seg=data
    val,end,status=exit_contact(data,r.signal,r.deadline_ns,r.side,r.center,cap)
    start=r.signal+LAT
    i=index_at(raw,t,seg,start)
    common=dict(id=r.id,day=r.day,split=r.split,signal=r.signal,end=end,status=status,variant=variant,risk=cap)
    names=["full","reserve","risk_equiv","adverse","on_recovery","on_progress"]
    if not np.isfinite(val):
        return [dict(**common,policy=k,pnl=np.nan,mae=np.nan,add_cash=np.nan,added=np.nan,
                     in_flight=np.nan,planned_risk=np.nan) for k in names]
    j=index_at(raw,t,seg,end)
    assert min(i,j)>=0 and seg[i]==seg[j]
    price=(a[i] if r.side>0 else b[i])/10.
    liquid=(b[i:j+1] if r.side>0 else a[i:j+1])/10.
    gain=r.side*(liquid-price)
    outpx=liquid[-1]
    trigger=end-LAT
    # Orders known before the exit trigger may finish during the close transit.
    times=np.maximum(start,t[i:j+1])
    valid=times<trigger
    adverse=first(valid&(gain<=-.5*cap+1e-8))
    recovered=-1
    if adverse>=0:
        suffix=gain[adverse:]
        flags=(suffix-np.minimum.accumulate(suffix)>=.125*cap-1e-8)&(suffix<0)
        idx=first(valid[adverse:]&flags)
        if idx>=0:recovered=adverse+idx
    progress=first(valid&(gain>=.25*cap-1e-8))
    rows=[]
    for name,node,base in (("full",-1,1.),("reserve",-1,1/3),("risk_equiv",-1,2/3),
                           ("adverse",adverse,1/3),("on_recovery",recovered,1/3),("on_progress",progress,1/3)):
        marks=base*gain
        extra=0.;pending=False;plan=base*cap
        if node>=0:
            arrive=int(times[node]+LAT)
            at=index_at(raw,t,seg,arrive)
            if at<i or at>j or seg[at]!=seg[i]:raise ValueError("add fill outside supported path")
            fill=(a[at] if r.side>0 else b[at])/10.
            off=at-i
            add_mark=(2/3)*r.side*(liquid[off:]-fill)
            marks[off:]+=add_mark
            extra=add_mark[-1]
            pending=arrive>=trigger
            plan+=(2/3)*max(0,cap+r.side*(fill-price))
        rows.append(dict(**common,policy=name,pnl=base*val+extra,mae=max(0,-marks.min()),add_cash=extra,
            added=node>=0,in_flight=pending,planned_risk=plan))
    return rows


def one(part):
    data=tape(part.day.iloc[0])
    raw,t,b,a,seg=data
    mid=(b+a)/20.
    out=[]
    for r in part.itertuples():
        i=index_at(raw,t,seg,r.signal)
        j=index_at(raw,t,seg,r.signal-300*NS)
        caps=[("fixed8",8.)]
        if j>=0 and seg[i]==seg[j]:
            caps.append(("past_range",float(np.clip(2*np.ptp(mid[j:i+1]),2.,16.))))
        for variant,cap in caps:
            out.extend(outcome(data,r,cap,variant))
    return out


def run():
    f,dates=universe()
    with ThreadPoolExecutor(2) as pool:
        rows=[r for part in pool.map(one,(g for _,g in f.groupby("day"))) for r in part]
    allrows=pd.DataFrame(rows)
    allrows.to_parquet(OUT/"size_candidates.parquet",index=False,compression="zstd")
    periods=(("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-25"))
    stat=[];weeks=[];ledgers=[]
    for (variant,policy),g in allrows.groupby(["variant","policy"]):
        for split,a,b in periods:
            q=g[g.day.between(a,b)]
            ledger=account(q)
            d=daily_results(ledger,[day for day in dates if a<=day<=b])
            d.index=pd.to_datetime(d.index)
            meta=dict(variant=variant,policy=policy,split=split)
            losses=ledger.pnl.dropna()
            stat.append(dict(**meta,candidates=len(q),adds=ledger.added.sum(),sum_add=ledger.add_cash.sum(),
                in_flight=ledger.in_flight.sum(),max_position_mae=ledger.mae.max(),largest_realized_loss=ledger.pnl.min(),
                es5=losses.nsmallest(max(1,int(np.ceil(.05*len(losses))))).mean(),**scores(d.net,d.attempts)))
            weeks.append(d.reset_index().assign(**meta));ledgers.append(ledger)
    pd.concat(weeks).to_parquet(OUT/"size_days.parquet",index=False)
    pd.concat(ledgers).to_parquet(OUT/"size_ledger.parquet",index=False)
    pd.DataFrame(stat).to_csv(OUT/"size_scores.csv",index=False)


if __name__=="__main__":run()
