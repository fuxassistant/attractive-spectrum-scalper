"""Select one trade policy using only preceding complete five-date account blocks."""
import numpy as np
import pandas as pd
from .features import OUT
from .evaluate import weeks
from .models import partition


def panels():
    e=pd.read_parquet(OUT/"event_daily.parquet")
    # Exclude analytical nulls and optional tree runs from this committed library.
    e=e[(e.control=="forecast")&e.model.isin(["geometry","renko","flow","flow_dwell","full"])]
    l=pd.read_parquet(OUT/"leg_daily.parquet")
    l=l[(l.control=="forecast")&~l.model.str.startswith("scramble")]
    p=pd.concat([e,l],ignore_index=True)
    p["policy"]=p.model+"/"+p.fit+"/"+p.arm
    assert not p.duplicated(["date","policy"]).any()
    return p


CORE={"geometry/day/fixed","full/day/fixed","full/week/runner","full/frozen/fixed",
      "ordered_2911/week/fixed","pooled_2911/week/fixed"}


def choose(net,orders,i,metric,force):
    x=net[i-40:i].reshape(8,5,-1)
    n=orders[i-40:i].sum(axis=0)
    good=np.isfinite(x).all(axis=1)
    sums=np.where(good,x.sum(axis=1),np.nan)
    if metric=="median":
        score=np.nanmedian(sums,axis=0)
    else:
        score=np.nanmean(sums,axis=0)
    eligible=(n>=40)&(good.sum(axis=0)>=6)&(np.isfinite(x).sum(axis=(0,1))>=35)
    score=np.where(eligible,score,-np.inf)
    best=int(np.argmax(score))
    if not np.isfinite(score[best]) or (score[best]<=0 and not force):return -1,0.
    return best,float(score[best])


def run():
    p=panels()
    accounts=[];traces=[]
    for bank,rows in (("core",p[p.policy.isin(CORE)]),("wide",p)):
        # Lexicographic tie handling is fixed in advance.
        net=rows.pivot(index="date",columns="policy",values="net").sort_index(axis=1)
        ordered=rows.pivot(index="date",columns="policy",values="attempts").reindex_like(net)
        known=rows.pivot(index="date",columns="policy",values="known_trades").reindex_like(net)
        a=net.to_numpy();n=ordered.to_numpy();kn=known.to_numpy()
        ds=np.asarray(net.index);idx=net.columns.to_numpy()
        week=pd.to_datetime(ds).to_period("W")
        for metric in ("median","mean"):
            for pace in ("frozen_june","daily","weekly"):
                for force in (False,True):
                    picks=[];selected=-1;score=0.
                    for i,d in enumerate(ds):
                        if i<40 or d<"2026-06-01":continue
                        if not picks or pace=="daily" or (pace=="weekly" and week[i]!=week[i-1]):
                            selected,score=choose(a,n,i,metric,force)
                        row=dict(date=d,split=partition(d),bank=bank,metric=metric,pace=pace,force=force,
                                 choice=idx[selected] if selected>=0 else "WAIT",past_score=score)
                        if selected<0:row.update(attempts=0,known_trades=0,unknown=False,net=0.)
                        else:row.update(attempts=int(n[i,selected]),known_trades=int(kn[i,selected]),
                                        unknown=not np.isfinite(a[i,selected]),net=a[i,selected])
                        picks.append(row)
                    trace=pd.DataFrame(picks)
                    traces.append(trace)
                    for split,g in trace.groupby("split"):
                        w=weeks(g);v=w.net.dropna()
                        accounts.append(dict(bank=bank,library=len(idx),metric=metric,pace=pace,force=force,split=split,
                                             days=len(g),wait_days=g.choice.eq("WAIT").sum(),
                                             days_with_action=(g.attempts>0).sum(),switches=(g.choice!=g.choice.shift()).sum()-1,
                                             attempts=g.attempts.sum(),entries_per_day=g.known_trades.mean(),
                                             unknown_days=g.unknown.sum(),known_weeks=len(v),positive_weeks=(v>1e-8).sum(),
                                             median_week=v.median(),worst_week=v.min(),known_days_net=g.net.sum(),
                                             median_day=g.net.median(),worst_day=g.net.min()))
    pd.concat(traces,ignore_index=True).to_parquet(OUT/"meta_daily.parquet",index=False)
    pd.DataFrame(accounts).to_csv(OUT/"meta_accounts.csv",index=False)


if __name__=="__main__":
    run()
