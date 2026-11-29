"""Structural stop consistency at intended entries. Same-open fill gaps are descriptive only."""
import numpy as np
import pandas as pd
from .run import OUT,cohorts
from .state import load_year
from experiments.amplitude_player_v1.account import date_interval


def run():
    roles=["all_active_learned_full","all_active_hard_full"]
    b=pd.read_parquet(OUT/"slots.parquet").query("role in @roles").copy()
    t=pd.read_parquet(OUT/"trades.parquet").query("role in @roles").copy()
    t=t.sort_values(["role","episode_id","entry"])
    t["leg"]=t.groupby(["role","episode_id"]).cumcount()+1
    src={}
    for y in [2024,2025,2026]:
        for s in load_year(y):
            src[s["episode_id"]]=s["signal_close"].copy()
    t["signal_close"]=[src[e][j] for e,j in zip(t.episode_id,t.entry)]
    t["signal_bad"]=t.side*(t.signal_close-t.stop)<=0
    t["fill_bad"]=t.side*(t.entry_price-t.stop)<=0
    t["date"]=pd.to_datetime(t.episode_id,unit="m",utc=True).dt.strftime("%Y-%m-%d")
    t["kind"]=np.select([t.signal_bad&t.fill_bad,t.signal_bad,t.fill_bad],
                        ["both","signal_only","fill_only"],default="neither")
    t.to_parquet(OUT/"geometry_legs.parquet",index=False)
    starts=t[t.signal_bad].groupby(["role","episode_id"]).leg.min().rename("first_blocked_leg")
    t=t.merge(starts,on=["role","episode_id"],how="left")
    realized=t[t.leg.lt(t.first_blocked_leg)].groupby(["role","episode_id"]).net.sum().rename("prefix_net")
    b=b.merge(starts,on=["role","episode_id"],how="left").merge(realized,on=["role","episode_id"],how="left")
    # Truncation is a terminal rule, so no unobserved future path or replacement fill is assumed.
    b["gate_net"]=b.net.where(b.first_blocked_leg.isna(),b.prefix_net.fillna(0))
    b["delta"]=b.gate_net-b.net
    b.to_parquet(OUT/"geometry_ending.parquet",index=False)
    rows=[]
    pairs=[]
    for cohort,dates in cohorts(b.date).items():
        for role in roles:
            sub=t[t.role.eq(role)&t.date.isin(dates)]
            for stage,z in [("all",sub),("first",sub[sub.leg==1]),("later",sub[sub.leg>1])]:
                for kind in ("both","signal_only","fill_only","neither"):
                    k=z[z.kind.eq(kind)]
                    rows.append(dict(cohort=cohort,role=role,stage=stage,category=kind,legs=len(k),
                                     known_cash=k.net.sum(),unpriced_treatment="completed legs only"))
            s=b[b.role.eq(role)&b.date.isin(dates)]
            lo,hi=date_interval(s.groupby("date").delta.sum())
            pairs.append(dict(cohort=cohort,role=role,slots=len(s),blocked=s.first_blocked_leg.notna().sum(),
                              original_unknown=s.net.isna().sum(),gate_unknown=s.gate_net.isna().sum(),
                              original_net=s.net.sum(),gate_net=s.gate_net.sum(),paired_delta=s.delta.sum(),low=lo,high=hi))
    pd.DataFrame(rows).to_csv(OUT/"geometry_audit.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"geometry_ending.csv",index=False)

if __name__=="__main__":
    run()
