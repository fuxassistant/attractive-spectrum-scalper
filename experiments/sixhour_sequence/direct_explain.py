"""Decompose expected account cash by causal entry type and compare entry-probability-matched sides."""
import numpy as np
import pandas as pd

from .dataset import OUT
from .direct_eval import PROBS
from .direct_week import Market, source
from .evaluate import weekly_view
from .robust_summary import adjacent_bootstrap


def contributions(f, p):
    """Forward event-level accounting on the observed tape. Each order's expected cash is additive."""
    rec=[]
    for d, g in f.groupby("day",sort=False):
        g=g.sort_values(["signal","id"],kind="stable")
        source=g.index.to_numpy()
        t=g.signal.to_numpy()
        cash=g[["pnl4","away_pnl4"]].to_numpy()
        if not np.isfinite(cash).all():continue
        release=g[["end4","away_end4"]].to_numpy()
        mass=np.zeros(len(g)+1);mass[0]=1.
        for k,key in enumerate(source):
            free=mass[k]
            a=p[key]*free
            mass[k+1]+=a[0]
            for j in range(2):
                target=max(k+1,np.searchsorted(t,release[k,j],side="left"))
                mass[target]+=a[j+1]
            rec.append((key,d,free,a[1],a[2],a[1]*cash[k,0],a[2]*cash[k,1]))
        if abs(mass[-1]-1)>1e-6:raise ValueError("Account probability lost")
    return pd.DataFrame(rec,columns=["row","day","free","toward","away","cash_toward","cash_away"]).set_index("row")


def run():
    f,cal=source()
    live=f[f.split.ne("train")]
    market=Market(f,cal)
    split_days={s:pd.Index(c.day) for s,c in market.cal[market.cal.fully_known].groupby("split")}
    reports=[];cells=[];difference=[]
    exact=pd.read_csv(OUT/"direct_expected.csv",dtype={"seed":str})
    tags=pd.DataFrame(index=f.index)
    tags["kind"]=f.kind;tags["clock"]=f.clock
    tags["distance"]=pd.cut(f.remain,[-np.inf,2.5,4.,np.inf],labels=["<=2.5","2.5–4",">4"])
    tags["minutes"]=pd.cut(f.minutes,[-np.inf,30.,90.,np.inf],labels=["<=30","30–90",">90"])
    for rep in ["geometry","latent"]:
        data=pd.read_parquet(OUT/("direct_"+rep+"_predictions.parquet"))
        for (goal,sched), g in data[data.seed.eq("ensemble")].groupby(["goal","schedule"]):
            idx=pd.Index(f.id).get_indexer(g.id)
            prob=np.zeros((len(f),3));prob[:,0]=1.
            prob[idx]=g[PROBS];prob/=prob.sum(1)[:,None]
            fair=prob.copy();fair[:,1:]=(1.-prob[:,0,None])/2
            mirrored=prob[:,[0,2,1]]
            toward=prob.copy();toward[:,1]=1.-prob[:,0];toward[:,2]=0.
            away=prob.copy();away[:,2]=1.-prob[:,0];away[:,1]=0.
            weekly={}
            controls={"learned":prob,"same_entry_fair_side":fair,"same_entry_swapped_side":mirrored,
                      "same_entry_always_toward":toward,"same_entry_always_away":away}
            for name,p in controls.items():
                contribution=contributions(live,p)
                contribution["cash"]=contribution.cash_toward+contribution.cash_away
                contribution["orders"]=contribution.toward+contribution.away
                for split,part in contribution.groupby(f.split):
                    meta=dict(representation=rep,goal=goal,schedule=sched,split=split)
                    calendar=market.cal[market.cal.split.eq(split)].day
                    daily=part.groupby("day")[["cash","orders"]].sum().reindex(calendar)
                    w=weekly_view(daily)
                    strict=w.loc[w.full_calendar,"cash"].dropna()
                    reports.append(dict(**meta,control=name,common_dates=daily.cash.count(),complete_weeks=len(strict),
                                        cash=daily.cash.sum(),median_week=strict.median(),positive_weeks=(strict>1e-8).sum(),
                                        orders=daily.orders.sum(),toward=part.toward.sum(),away=part.away.sum()))
                    weekly[(split,name)]=strict
                    if name!="learned":continue
                    ref=exact[(exact.seed.eq("ensemble"))&exact.representation.eq(rep)&exact.goal.eq(goal)&
                              exact.schedule.eq(sched)&exact.split.eq(split)].iloc[0]
                    np.testing.assert_allclose([part.cash.sum(),part.orders.sum()],[ref.cash_known,ref.expected_orders],atol=1e-5)
                    for tag in tags:
                        for v,group in part.groupby(tags[tag],observed=True):
                            cells.append(dict(**meta,feature=tag,bucket=str(v),opportunities=len(group),
                                              effectively_flat=group.free.sum(),expected_toward=group.toward.sum(),
                                              expected_away=group.away.sum(),cash_toward=group.cash_toward.sum(),
                                              cash_away=group.cash_away.sum(),cash=group.cash.sum(),
                                              expected_cash_per_order=group.cash.sum()/max(1e-10,group.orders.sum())))
            for split in live.split.unique():
                for ctrl in controls.keys()-{"learned"}:
                    v=pd.concat([weekly[(split,"learned")],weekly[(split,ctrl)]],axis=1).dropna().sort_index()
                    difference.append(dict(representation=rep,goal=goal,schedule=sched,split=split,control=ctrl,
                        **adjacent_bootstrap(v.to_numpy(),v.index.start_time)))
    pd.DataFrame(reports).to_csv(OUT/"direct_matched_side.csv",index=False)
    pd.DataFrame(cells).to_csv(OUT/"direct_mechanisms.csv",index=False)
    pd.DataFrame(difference).to_csv(OUT/"direct_matched_side_weekly.csv",index=False)


if __name__=="__main__":run()
