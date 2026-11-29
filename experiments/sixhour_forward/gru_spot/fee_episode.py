"""Trace net cash while the neutral and analytically repriced spot policies disagree."""
import numpy as np
import pandas as pd

from .fee_context import OUT
from .market import DEST


def which(old,new):
    if old==new:return "hold"
    if new==0:return "close"
    if old==0:return "open"
    return "reverse"


def orders(pos,g):
    step=pos-np.r_[0,pos[:-1]]
    px=np.where(np.abs(step)==1,np.where(step>0,g.fill_one_ask,g.fill_one_bid),np.where(step>0,g.two_ask,g.two_bid))
    return np.where(step==0,0.,-step*px-abs(step)*.125)


def run(seed):
    path=OUT/f"feecontext_seed{seed}_oneway0.225"/"action_repricing"
    s=pd.read_parquet(DEST/"schedule.parquet").sort_values("available_ms")
    f=pd.read_parquet(OUT/"decision_cost.parquet",columns=["day","reference16"])
    days=set(f.loc[f.reference16,"day"])
    cash=pd.read_csv(path/"daily.csv").query("anchor=='daily_10000'")
    rows=[]
    a=pd.read_parquet(path/"actions.parquet").query("anchor=='daily_10000' and condition in ['neutral','walk_by_size']")
    for (day,rule),p in a[a.day.isin(days)].groupby(["day","rule"]):
        daily=cash[cash.day.eq(day)&cash.rule.eq(rule)].set_index("condition")
        if daily.loc[["neutral","walk_by_size"],"net"].isna().any():continue
        x=p.pivot(index="available_ms",columns="condition",values="position").sort_index()
        g=s[s.day.eq(day)].set_index("available_ms").reindex(x.index)
        first=x.neutral.to_numpy(dtype=int);new=x.walk_by_size.to_numpy(dtype=int)
        assert first[-1]==new[-1]==0 and max(first.max(),new.max())<9
        difference=orders(new,g)-orders(first,g)
        total=[]
        active=-1
        for i in range(len(x)):
            if first[i]!=new[i] and active<0:active=i
            if first[i]==new[i] and active>=0:
                j=active
                prev=0 if j==0 else int(first[j-1])
                delta=difference[j:i+1].sum()
                total.append(delta)
                rows.append(dict(day=day,rule=rule,start_ms=x.index[j],end_ms=x.index[i],
                    minutes=(x.index[i]-x.index[j])/60000,previous=prev,neutral_first=first[j],new_first=new[j],
                    neutral_action=which(prev,first[j]),new_action=which(prev,new[j]),end_position=first[i],
                    start_mid=(g.decision_bid.iat[j]+g.decision_ask.iat[j])/2,
                    end_mid=(g.decision_bid.iat[i]+g.decision_ask.iat[i])/2,cash_difference=delta))
                active=-1
        assert active==-1 and abs(sum(total)-(daily.loc["walk_by_size","net"]-daily.loc["neutral","net"]))<1e-6
    ep=pd.DataFrame(rows)
    ep.to_csv(path/"divergence_episodes.csv",index=False)
    stat=ep.groupby(["rule","neutral_action","new_action"]).cash_difference.agg(
        episodes="size",sum="sum",median="median",positive=lambda z:(z>1e-8).sum(),worst="min",best="max").reset_index()
    stat.to_csv(path/"divergence_summary.csv",index=False)


if __name__=="__main__":
    for s in (31,73):run(s)
