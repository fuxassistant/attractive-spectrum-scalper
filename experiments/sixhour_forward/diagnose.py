"""Separate profitable returns, stopped paths, timed exits, stale quotes and calendar gaps."""
import json

import numpy as np
import pandas as pd

from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,NS,index_at
from .source import OUT


def gaps():
    x=pd.read_parquet(OUT/"inputs/decisions.parquet")
    y=pd.read_parquet(OUT/"outcomes/orders.parquet").query("gap==0")
    f=x.merge(y[y.pnl.isna()][["id","cap"]].drop_duplicates(),on="id",validate="one_to_many")
    rows=[]
    for day,g in f.groupby("day"):
        raw,t,b,a,seg=tape(day)
        for r in g.itertuples():
            i=index_at(raw,t,seg,r.signal)
            j=index_at(raw,t,seg,r.signal+LAT)
            dl=index_at(raw,t,seg,r.deadline_ns+LAT)
            other=np.flatnonzero(seg[max(i,0):]!=seg[i])
            k=i+other[0] if len(other) else len(t)
            prev=t[k-1]
            next_ok=np.flatnonzero(seg[k:]>=0)
            next_stamp=t[k+next_ok[0]] if len(next_ok) else -1
            reason="gap_before_clock" if prev<r.deadline_ns else "exit_latency_unavailable"
            rows.append(dict(id=r.id,day=day,bank=r.bank,cap=r.cap,signal=r.signal,clock=r.clock,
                             deadline=r.deadline_ns,own_segment=seg[i],entry_index=j,deadline_index=dl,
                             prior_quote=prev,next_supported_quote=next_stamp,last_mid=(b[k-1]+a[k-1])/20,
                             next_mid=(b[k+next_ok[0]]+a[k+next_ok[0]])/20 if len(next_ok) else np.nan,
                             gap_seconds=(next_stamp-prev)/NS if next_stamp>0 else np.nan,reason=reason))
    return pd.DataFrame(rows)


def run():
    root=OUT/"results"
    g=gaps()
    g.to_csv(root/"unknown_paths.csv",index=False)
    y=pd.read_parquet(OUT/"outcomes/orders.parquet").query("gap==0")
    ledger=pd.read_parquet(root/"ledger.parquet").query("bank=='clock' and policy=='geometry_wide' and gap==0").copy()
    ledger=ledger.merge(y[["id","cap","mae"]],on=["id","cap"],validate="one_to_one")
    for col in ("returns","status"):
        ledger[col]=ledger[col].fillna(-1)
    rows=[]
    for (cap,ret,status),f in ledger.groupby(["cap","returns","status"]):
        p=f.pnl.dropna()
        rows.append(dict(cap=cap,physical=ret,exit_code=status,n=len(f),known=len(p),net=p.sum(min_count=1),
                         gain_rate=(p>0).mean(),mean=p.mean(),median=p.median(),worst=p.min(),
                         mae_median=f.mae.median(),mae_max=f.mae.max()))
    pd.DataFrame(rows).to_csv(root/"cash_components.csv",index=False)
    dx=pd.read_csv(root/"daily.csv")
    dx=dx[(dx.bank=="clock")&(dx.gap==0)&np.isinf(dx.cap)&(dx.policy=="geometry_wide")]
    event=pd.read_parquet(OUT/"outcomes/all_event_routes.parquet")
    slots=pd.read_parquet(OUT/"inputs/origin_slots.parquet")
    return dict(occupied_unknown_ids=list(ledger[ledger.pnl.isna()].id),known_dates=dx.net.notna().sum(),
                six_complete_day_sum=dx[dx.net.notna()&(dx.day<"2026-09-14")].net.sum(),
                slots=len(slots),supported=slots.origin_supported.sum(),routes=len(event))


if __name__=="__main__":
    print(run())
