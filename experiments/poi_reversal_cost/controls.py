"""Matched random admission and a distance-only control for promising filtered entries."""
import numpy as np
import pandas as pd
from numba import njit
from experiments.adaptive_poi_route.learn import week_interval
from .build import OUT,PARENT
from .report import apply_arm,summarize


@njit(nogil=True)
def trade(ds,stamp,end,cash,mask,nd):
    daily=np.zeros(nd)
    opens=np.zeros(nd,np.int64)
    old=busy=-1
    for i in range(len(mask)):
        if old!=ds[i]:
            old=ds[i]
            busy=-1
        if not mask[i] or stamp[i]<busy:
            continue
        opens[old]+=1
        if not np.isfinite(cash[i]):
            daily[old]=np.nan
            busy=np.iinfo(np.int64).max
        else:
            daily[old]+=cash[i]
            busy=end[i]
    return daily,opens


def run():
    f=pd.read_parquet(OUT/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'")
    pred=pd.read_parquet(OUT/"predictions.parquet")
    cal=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    rows=[];cohorts=[];quartiles=[]
    for model,h in pred.groupby("model"):
        g=f.merge(h[["id","prob","expected_lip"]],on="id",validate="one_to_one")
        train=g.split.eq("train")
        prob_cut=g.loc[train,"prob"].quantile(.75)
        bins=g.loc[train,"remain"].quantile([.25,.5,.75]).unique()
        g["room_bin"]=np.searchsorted(bins,g.remain)
        for split in ("cal","test"):
            p=g[g.split==split].sort_values(["signal","id"]).reset_index(drop=True)
            boundaries=g.loc[train,"prob"].quantile([.25,.5,.75]).to_numpy()
            for band,group in p.groupby(np.searchsorted(boundaries,p.prob,side="right")+1):
                quartiles.append(dict(model=model,split=split,quartile=band,n=len(group),known=group.returns.count(),
                    returned=group.returns.mean(),forecast=group.prob.mean(),typical_remain=group.remain.median(),
                    typical_minutes=group.minutes.median(),lip_gain=group.lip.mean(),trail_gain=group.trail.mean()))
            dates=sorted(cal.loc[cal.split==split,"day"])
            ds=pd.Categorical(p.day,categories=dates).codes.astype(np.int64)
            arrays=(ds,p.signal.to_numpy(),p.lip_end.to_numpy(),p.lip.to_numpy())
            for policy,mask in [("high_probability_lip",p.prob>=prob_cut),("positive_lip",p.expected_lip>0),
                                ("nearest_quarter",p.remain<=bins[0])]:
                choose=mask.to_numpy()
                actual,n=trade(*arrays,choose,len(dates))
                selected=p[mask]
                _,led,_=summarize(apply_arm(selected,"lip"),dates)
                cohorts.append(dict(model=model,split=split,policy=policy,proposals=len(selected),fills=len(led),
                    return_known=selected.returns.count(),returned=selected.returns.sum(),take=led.lip_take.mean(),
                    cash=np.nansum(actual),mean_remain=selected.remain.mean(),winners=(led.pnl>0).sum()))
                for name,cols in [("day",["day"]),("day_and_distance",["day","room_bin"])]:
                    clusters=[v for v in p.groupby(cols).indices.values() if 0<choose[v].sum()<len(v)]
                    rng=np.random.default_rng(804905)
                    null=[];counts=[]
                    for _ in range(500):
                        flags=choose.copy()
                        for ix in clusters:
                            flags[ix]=rng.permutation(choose[ix])
                        cash,ns=trade(*arrays,flags,len(dates))
                        null.append(cash);counts.append(ns)
                    null=np.asarray(null)
                    complete=np.isfinite(actual)&np.isfinite(null).all(axis=0)
                    diff=pd.Series(actual[complete]-null[:,complete].mean(axis=0),index=np.array(dates)[complete])
                    lo,hi,_=week_interval(diff)
                    rows.append(dict(model=model,split=split,policy=policy,matched=name,complete=complete.sum(),
                        observed=actual[complete].sum(),avg_null=null[:,complete].sum(axis=1).mean(),
                        opens=n[complete].sum(),avg_null_opens=np.array(counts)[:,complete].sum(axis=1).mean(),
                        delta=diff.sum(),lo=lo,hi=hi,shufflable=sum(len(v) for v in clusters)))
    pd.DataFrame(rows).to_csv(OUT/"matched_admission.csv",index=False)
    pd.DataFrame(cohorts).to_csv(OUT/"selected_episodes.csv",index=False)
    pd.DataFrame(quartiles).to_csv(OUT/"return_bands.csv",index=False)


if __name__=="__main__":
    run()
