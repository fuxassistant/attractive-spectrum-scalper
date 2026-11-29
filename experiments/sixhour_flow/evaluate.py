"""One-position execution replay and separate reachability/first-passage scores."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .features import OUT
from .models import partition

TIERS=("geometry","renko","flow","both","signed")
FITS=("frozen","day","week")


def calendar():
    past=pd.read_csv("research_results/session_poi_profile/sessions.csv").day
    extra=pd.read_parquet("research_results/sixhour_forward/inputs/decisions.parquet",columns=["day"]).day
    return sorted(set(past)|set(extra))


def ledger(f,score,pay,end,days,threshold=0.):
    valid=np.isfinite(score)&(score>threshold)
    selected=f.loc[valid,["date","decision_ns","uid",pay,end]].copy()
    selected["rank"]=score[valid]
    selected=selected.sort_values(["decision_ns","rank","uid"],ascending=[True,False,True],kind="stable")
    selected=selected.drop_duplicates("decision_ns").rename(columns={pay:"cash",end:"closed"})
    accepted=[]
    busy=-1
    current=None
    for r in selected.itertuples():
        if current!=r.date:
            current=r.date
            busy=-1
        if busy>=r.decision_ns:
            continue
        accepted.append((r.date,r.uid,r.decision_ns,r.closed,r.cash))
        busy=r.closed if np.isfinite(r.cash) else np.iinfo("int64").max
    deals=pd.DataFrame(accepted,columns=["date","uid","decision_ns","end","cash"])
    by=deals.groupby("date").cash
    daily=pd.DataFrame({"date":days}).set_index("date")
    daily["attempts"]=by.size().reindex(days,fill_value=0)
    daily["known_trades"]=by.count().reindex(days,fill_value=0)
    daily["known_piece"]=by.sum().reindex(days,fill_value=0.)
    daily["unknown"]=daily.attempts>daily.known_trades
    daily["net"]=daily.known_piece.where(~daily.unknown)
    return daily.reset_index(),deals


def weeks(day):
    g=day.copy()
    g["week"]=pd.to_datetime(g.date).dt.to_period("W-SUN").astype(str).str[:10]
    w=g.groupby("week").agg(n_days=("date","size"),active=("attempts",lambda v:(v>0).sum()),
                          attempts=("attempts","sum"),unknown=("unknown","sum"),net=("net","sum"))
    w.loc[w.unknown>0,"net"]=np.nan
    return w


def metrics(d,tr):
    w=weeks(d)
    q=w.net.dropna()
    full=w.net[w.n_days>=4].dropna()
    return dict(days=len(d),active_days=int((d.attempts>0).sum()),unknown_days=int(d.unknown.sum()),
                attempts=int(d.attempts.sum()),known_trades=int(d.known_trades.sum()),fill_per_day=d.known_trades.mean(),
                positive_days=int((d.net>1e-8).sum()),median_day=d.net.median(),worst_day=d.net.min(),
                known_trades_net=tr.cash.sum(),known_days_net=d.net.sum(),weeks=len(w),known_weeks=len(q),
                plus_weeks=int((q>1e-8).sum()),median_week=q.median(),worst_week=q.min(),median_4plus=full.median(),
                known_4plus=len(full),unknown_trades=int(tr.cash.isna().sum()),worst_trade=tr.cash.min())


def prediction_score(f,name):
    result=[]
    for tier in TIERS:
        for fit in FITS:
            for split,g in f.groupby("split"):
                tasks=[("reached","reached"),("first","target_first"),("cash","pay"),("alt","alt_pay")]
                if name!="return":
                    tasks.extend([("room","room"),("loss","mae")])
                for tag,ycol in tasks:
                    y=g[ycol].to_numpy()
                    p=g[f"{tier}_{tag}_{fit}"].to_numpy()
                    use=np.isfinite(y)&np.isfinite(p)
                    y,p=y[use],p[use]
                    if tag in ("room","loss"):
                        y=np.log1p(y)
                    if tag in ("reached","first"):
                        p=np.clip(p,0,1)
                    error=(y-p)**2
                    loss=error if tag in ("reached","first") else np.abs(y-p)
                    rank=spearmanr(y,p).statistic if len(y) and np.std(p)>0 else np.nan
                    result.append(dict(panel=name,tier=tier,fit=fit,split=split,target=tag,rows=len(y),
                                       loss=loss.mean(),rank=rank,observed=y.mean(),estimate=p.mean()))
    return result


def run():
    daily_parts=[]; deals_parts=[]; stats=[]; forecast=[]
    dates=calendar()
    for name in ("grid60","grid9","return"):
        f=pd.read_parquet(OUT/(name+"_predictions.parquet"))
        forecast.extend(prediction_score(f,name))
        panel=pd.read_parquet(OUT/(name+".parquet"),columns=["uid","g_reward" if name!="return" else "remain"])
        f=f.merge(panel,on="uid",validate="one_to_one").reset_index(drop=True)
        days=[d for d in dates if partition(d)!="train" and (name=="return" or d in set(f.date))]
        rng=np.random.default_rng(4123)
        random=rng.random(len(f))
        nearest=-f["remain" if name=="return" else "g_reward"].to_numpy()
        policies=[("always","base","mechanical",nearest,-np.inf),("always","alt","mechanical",nearest,-np.inf),
                  ("wait","base","mechanical",np.zeros(len(f)),0.),("random","base","mechanical",random,0.)]
        for tier in TIERS:
            for fit in FITS:
                for arm,key in [("base","cash"),("alt","alt")]:
                    policies.append((tier,arm,fit,f[f"{tier}_{key}_{fit}"].to_numpy(),0.))
        for tier,arm,fit,rank,th in policies:
            d,deals=ledger(f,rank,"pay" if arm=="base" else "alt_pay","end" if arm=="base" else "alt_end",days,th)
            for t in (d,deals):
                t["panel"]=name; t["tier"]=tier; t["arm"]=arm; t["fit"]=fit
                t["split"]=t.date.map(partition)
            daily_parts.append(d); deals_parts.append(deals)
            for split,part in d.groupby("split"):
                stats.append(dict(panel=name,tier=tier,arm=arm,fit=fit,split=split,
                                  **metrics(part,deals[deals.split==split])))
    pd.DataFrame(stats).to_csv(OUT/"account.csv",index=False)
    pd.DataFrame(forecast).to_csv(OUT/"forecast_scores.csv",index=False)
    pd.concat(daily_parts,ignore_index=True).to_parquet(OUT/"daily.parquet",index=False)
    pd.concat(deals_parts,ignore_index=True).to_parquet(OUT/"deals.parquet",index=False)


if __name__=="__main__":
    run()
