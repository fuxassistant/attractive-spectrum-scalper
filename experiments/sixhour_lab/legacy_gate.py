"""Does a previously executed legacy spot hypothesis improve native GC 4-out/2-back?"""
import argparse
from datetime import datetime,timezone
import time
import numpy as np
import pandas as pd
from .day_budget import universe
from .legacy import RESULT,SCRATCH
from .weekly import OUT,scores
from experiments.poi_reversal_cost.build import OUT as OLD
from experiments.poi_reversal_cost.report import account
from experiments.adaptive_poi_route.learn import daily_results

PERIODS=(("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-09"))


def paired_state(f,history):
    h=history.sort_values(["known_ns","available_ms"],kind="stable")
    clocks=h.known_ns.to_numpy()
    idx=np.searchsorted(clocks,f.signal.to_numpy(),"right")-1
    safe=np.maximum(idx,0)
    age=(f.signal.to_numpy()-clocks[safe])/1e9
    seen=(idx>=0)&(age>=0)&(age<=360)
    z=f.copy()
    z["legacy_side"]=np.where(seen,h.position.to_numpy()[safe],np.nan)
    z["legacy_age"]=np.where(seen,age,np.nan)
    z["legacy_known"]=np.where(seen,clocks[safe],-1)
    z["alignment"]=z.side*z.legacy_side
    assert (z.loc[seen,"legacy_known"]<=z.loc[seen,"signal"]).all()
    return z


def run(seed,fee,until):
    key=f"seed{seed}_oneway{fee:g}"
    target=RESULT/key
    if (target/"gate_scores.csv").exists():return
    while not (target/"metrics.csv").exists():
        if datetime.now(timezone.utc)>=until:return
        time.sleep(25)
    columns=["available_ms","fill_ms","position"]
    h=pd.concat([pd.read_parquet(p,columns=columns) for p in sorted((SCRATCH/key/"weeks").glob("*/enriched_adaptive_decisions.parquet"))])
    h["known_ns"]=np.maximum(h.available_ms,h.fill_ms)*1_000_000+100_000_000
    f,dates=universe()
    f=paired_state(f,h)
    old_states=pd.read_parquet(OLD/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'")[["id","remain"]]
    new=OUT.parent/"sixhour_forward"
    new_states=pd.read_parquet(new/"inputs/decisions.parquet")[["id","remain"]]
    f=f.merge(pd.concat([old_states,new_states]),on="id",validate="one_to_one")
    a=pd.read_parquet(OLD/"contact_orders.parquet").query("radius==4")
    b=pd.read_parquet(new/"outcomes/orders.parquet").query("bank=='clock' and gap==0")
    arms=pd.concat([a[["id","cap","pnl","end"]],b[["id","cap","pnl","end"]]],ignore_index=True)
    rows=[];contexts=[];nulls=[]
    for cap in (4.,np.inf):
        g=f.merge(arms[arms.cap==cap],on="id",validate="one_to_one").sort_values(["signal","id"])
        for split,l,u in PERIODS:
            orig=g[g.day.between(l,u)]
            g1=orig[orig.alignment.notna()].copy().reset_index(drop=True)
            calendar=[dt for dt in dates if l<=dt<=u]
            for state,part in g1.groupby("alignment"):
                contexts.append(dict(split=split,cap=cap,state=state,n=len(part),known=part.pnl.count(),
                    avg=part.pnl.mean(),hit=(part.pnl.dropna()>0).mean(),mean_cash=part.pnl.sum(),
                    room=part.remain.median(),age=part.legacy_age.median(),all_signals=len(orig)))
            masks={"common":np.ones(len(g1),bool),"aligned":g1.alignment.eq(1).to_numpy(),
                "flat":g1.alignment.eq(0).to_numpy(),"opposed":g1.alignment.eq(-1).to_numpy(),
                "skip_opposed":g1.alignment.ne(-1).to_numpy(),"half_opposed":np.ones(len(g1),bool)}
            hour=(g1.signal//3_600_000_000_000).astype(int)
            bins=pd.cut(g1.remain,[-np.inf,2,4,8,np.inf],labels=False)
            grouped=list(g1.groupby([hour,bins,g1.side],sort=False).indices.values())
            for policy,mask in masks.items():
                selected=g1.loc[mask].copy()
                if policy=="half_opposed":selected["pnl"]=selected.pnl*np.where(selected.alignment<0,.5,1.)
                led=account(selected)
                day=daily_results(led,calendar);day.index=pd.to_datetime(day.index)
                base=dict(split=split,cap=cap,policy=policy)
                rows.append(dict(**base,parent_count=len(orig),visible=len(g1),selected=len(selected),
                    **scores(day.net,day.attempts)))
                if policy not in ("aligned","skip_opposed"):continue
                # Preserve count within the same dated hour, side, and room band.
                # Singleton strata cannot change membership and are explicitly counted.
                rng=np.random.default_rng(11719);movable=0
                for rep in range(200):
                    idx=[];change=0
                    for group in grouped:
                        n=mask[group].sum()
                        if n and n<len(group):
                            change+=n;idx.extend(rng.choice(group,n,replace=False))
                        elif n:idx.extend(group)
                    movable=change
                    alt=account(g1.iloc[idx])
                    alt_day=daily_results(alt,calendar);alt_day.index=pd.to_datetime(alt_day.index)
                    # Compare all methods on the original and sampled commonly known dates.
                    common=day.net.notna()&alt_day.net.notna()
                    applicable=pd.DataFrame(dict(real=day.net.where(common),ctrl=alt_day.net.where(common)))
                    gg=applicable.groupby(applicable.index.to_period("W-SUN"))
                    week=gg.sum().where(gg.count().eq(gg.size(),axis=0)).dropna()
                    nulls.append(dict(**base,rep=rep,movable=movable,sampled=len(idx),paired_weeks=len(week),
                        delta_week_median=week.real.median()-week.ctrl.median(),paired_net=(day.net[common]-alt_day.net[common]).sum()))
    pd.DataFrame(contexts).to_csv(target/"gate_states.csv",index=False)
    pd.DataFrame(nulls).to_csv(target/"gate_nulls.csv",index=False)
    f[["id","day","signal","side","legacy_side","legacy_age","legacy_known","alignment"]].to_parquet(target/"gate_features.parquet",index=False)
    pd.DataFrame(rows).to_csv(target/"gate_scores.csv",index=False)
    print(key,"legacy gate complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--until",required=True);p.add_argument("--costs",nargs="+",type=float,default=[.1,.225])
    a=p.parse_args()
    for fee in a.costs:run(31,fee,datetime.fromisoformat(a.until))
