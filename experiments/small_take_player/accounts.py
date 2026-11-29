"""Capacity-one replay with diagnostics for unknown fills and frequency-matched requests."""
import json

import numpy as np
import pandas as pd
from numba import njit

from .build import SPECIAL, SPECS
from .engine import LOCK, STOP, TAKE, TIMER
from .inputs import MS100, NS, OUT
from .learn import KEY, read_frames


NAMES=list(SPECS)+list(SPECIAL)
IDX={name:j for j,name in enumerate(NAMES)}
HORIZONS=np.array([SPECS.get(name,(300,))[0]*NS for name in NAMES],dtype="int64")
RANDOM_N=1000


def period(day):
    if day<"2026-08-01":
        return "development"
    if day<="2026-09-01":
        return "archive"
    if day<"2026-09-21":
        return "september_early"
    return "chart_day" if day=="2026-09-23" else "september_late"


@njit(cache=True)
def walk(times,request,actions,ends,cash):
    free=-1
    picked=np.zeros(len(times),np.bool_)
    net=0.
    known=n=0
    for i in range(len(times)):
        side=request[i]
        if side<0 or times[i]<free:
            continue
        act=actions[i,side]
        end=ends[i,side,act]
        if end>=0:
            net+=cash[i,side,act]
            known+=1
            free=end
        else:
            free=times[i]+2*MS100+HORIZONS[act]
        n+=1
        picked[i]=True
    return picked,net,n,n-known


def summary(ledger):
    cash=ledger.cash.dropna()
    losses=cash[cash<0]
    wins=cash[cash>0]
    # After missing cash restart the balance reference. Each observed excursion is real.
    balance=peak=dd=0.
    for row in ledger.itertuples():
        if not np.isfinite(row.cash):
            balance=peak=0.
            continue
        dd=max(dd,row.dd,peak-(balance+row.low))
        peak=max(peak,balance+row.high)
        balance+=row.cash
    locks=ledger[ledger.reason.eq(LOCK)&ledger.cash.notna()]
    return dict(n=len(ledger),known=len(cash),unknown=len(ledger)-len(cash),
                net_known=cash.sum(),wins=len(wins),win_share=len(wins)/len(cash) if len(cash) else np.nan,
                avg_win=wins.mean(),avg_loss=losses.mean(),worst=cash.min(),best=cash.max(),
                without_best_two=cash.sum()-cash.nlargest(2).sum(),mtm_dd_observed=dd,
                stop=(ledger.reason==STOP).sum(),target=(ledger.reason==TAKE).sum(),
                timer=(ledger.reason==TIMER).sum(),armed=(ledger.arm>=0).sum(),protected_exit=len(locks),
                protected_negative=locks.cash.lt(0).sum(),large_wins=cash.ge(3).sum(),
                large_win_cash=cash[cash.ge(3)].sum(),mean_seconds=ledger.hold_s.mean())


def matrices(f,g,field,names=NAMES):
    return np.stack([p[[n+"_"+field for n in names]].to_numpy() for p in [f,g]],axis=1)


def shuffled(v,groups,rng):
    result=v.copy()
    for ix in groups:
        if len(ix)>1:
            result[ix]=v[rng.permutation(ix)]
    return result


def day_accounts(data,cal,day,rng):
    order=["signal_ns","priority","id"]
    base=data[data.relative.eq(1)].sort_values(order).reset_index(drop=True)
    other=data[data.relative.eq(-1)].sort_values(order).reset_index(drop=True)
    assert np.array_equal(base.id,other.id)
    n=len(base)
    times=base.signal_ns.to_numpy()
    ok=base.signal_ok.to_numpy()
    net=matrices(base,other,"cash")
    ends=matrices(base,other,"end")
    stages=np.column_stack([base.stage,other.stage])
    frames=(base,other)
    all_follow=np.where(ok,0,-1)
    def fixed(name):
        return np.full((n,2),IDX[name])
    def manager(tier):
        key=tier+"_act"
        return np.column_stack([p[key].map(IDX).to_numpy() for p in frames])
    def request(tier,style,rank=False):
        key=tier+"_"+style
        value=np.column_stack([p[key+"_ev"].to_numpy() for p in frames])
        side=value.argmax(axis=1)
        best=value.max(axis=1)
        bound=cal[key]["rank_cutoff"] if rank else 0.
        return np.where(ok & (best>bound),side,-1)
    def pack(req,actions,ids):
        k=np.flatnonzero(ids)
        side=req[k]
        act=actions[k,side]
        selected=base.loc[k,["day","id","signal_ns","hour","scale","family3"]].reset_index(drop=True)
        selected["side"]=np.where(side==0,base.side.to_numpy()[k],-base.side.to_numpy()[k])
        selected["relative"]=1-2*side
        selected["action"]=np.array(NAMES)[act]
        selected["stage"]=stages[k,side]
        for field in ("cash","end","reason","low","high","dd","arm","changed","trigger"):
            selected[field]=matrices(base,other,field)[k,side,act]
        selected["hold_s"]=np.where(selected.end>=0,(selected.end-selected.signal_ns-MS100)/NS,np.nan)
        return selected
    joint=request("full","joint")
    rank=request("full","joint",True)
    supplement="augmented_act" in data.columns
    all_plans={name:(all_follow,fixed(name)) for name in NAMES if name!="add" or (supplement and day>"2026-09-01")}
    all_plans.update(wait=(np.full(n,-1),fixed("small")),
                     opposite_small=(np.where(ok,1,-1),fixed("small")),
                     reach_only=(np.where(ok & base.p_either.gt(cal["reach_cutoff"]),0,-1),fixed("small")),
                     manage_all=(all_follow,manager("full")),
                     geometry=(request("geometry","joint"),manager("geometry")),
                     ev_fixed=(request("full","fixed"),manager("full")),
                     joint=(joint,manager("full")),joint_small=(joint,fixed("small")),
                     joint_mechanic=(np.where(joint>=0,0,-1),fixed("small")),
                     rank_joint=(rank,manager("full")))
    if supplement and day>"2026-09-11":
        all_plans["joint_add"]=(joint,manager("augmented"))
        all_plans["manage_all_add"]=(all_follow,manager("augmented"))
    daily=[]
    ledgers=[]
    controls=[]
    tier=period(day)
    entry_groups=list(base.assign(bucket=(base.hour.fillna(0)//3).astype(int)).loc[ok].groupby(
        ["bucket","scale","family3"]).groups.values())
    entry_groups=[np.asarray(z) for z in entry_groups]
    for name,(req,actions) in all_plans.items():
        picked,total,count,unknown=walk(times,req,actions,ends,net)
        ledger=pack(req,actions,picked).assign(policy=name,period=tier)
        daily.append(dict(day=day,policy=name,period=tier,requests=(req>=0).sum(),**summary(ledger)))
        ledgers.append(ledger)
        if name not in ("joint","rank_joint","manage_all","joint_add","manage_all_add","reach_only"):
            continue
        task_kinds=["actions"] if name.startswith("manage_all") else ["entries","actions"]
        if name=="reach_only":
            task_kinds=["entries"]
        # Shuffle stage decisions only among offered and requested sides with that same available branch.
        groups=[]
        for side in range(2):
            temp=base.assign(bucket=(base.hour.fillna(0)//3).astype(int),branch=stages[:,side])
            indexes=temp.loc[(req==side)&(temp.branch!=0)].groupby(["bucket","branch"]).groups.values()
            groups.append([np.asarray(z) for z in indexes])
        for task in task_kinds:
            for rep in range(RANDOM_N):
                if task=="entries":
                    r=shuffled(req,entry_groups,rng)
                    choice=actions
                else:
                    r=req
                    choice=np.column_stack([shuffled(actions[:,k],groups[k],rng) for k in range(2)])
                _,money,taken,missing=walk(times,r,choice,ends,net)
                controls.append((day,tier,name,task,rep,money,taken,missing))
    return daily,ledgers,controls


def main(dest=OUT):
    pred=pd.read_parquet(dest/"decisions.parquet")
    paths=read_frames("paths",dest).drop(columns="stage")
    z=pred.merge(paths,on=KEY,validate="one_to_one")
    z=z[z.day.ge("2026-08-01")]
    cal=json.loads((dest/"calibration.json").read_text())
    rng=np.random.default_rng(15291)
    daily,ledgers,controls=[],[],[]
    for day,group in z.groupby("day"):
        d,l,c=day_accounts(group,cal,day,rng)
        daily.extend(d)
        ledgers.extend(l)
        controls.extend(c)
    daily=pd.DataFrame(daily)
    ledger=pd.concat(ledgers,ignore_index=True)
    ledger.to_parquet(dest/"ledger.parquet",index=False)
    daily.to_csv(dest/"daily.csv",index=False)
    rows=[]
    for (tier,name),g in daily.groupby(["period","policy"]):
        trades=ledger[ledger.period.eq(tier)&ledger.policy.eq(name)].sort_values("signal_ns")
        stats=summary(trades)
        rows.append(dict(period=tier,policy=name,requests=g.requests.sum(),days=len(g),
                         positive_days=g.net_known.gt(0).sum(),active_days=g.n.gt(0).sum(),
                         complete_days=g.unknown.eq(0).sum(),net_complete=g.loc[g.unknown.eq(0),"net_known"].sum(),**stats))
    pd.DataFrame(rows).to_csv(dest/"accounts.csv",index=False)
    controls=pd.DataFrame(controls,columns=["day","period","policy","shuffle","rep","net","n","unknown"])
    controls.to_parquet(dest/"random_daily.parquet",index=False)
    draws=controls.groupby(["period","policy","shuffle","rep"])[["net","n","unknown"]].sum().reset_index()
    null=[]
    for (tier,name,task),g in draws.groupby(["period","policy","shuffle"]):
        actual=daily[daily.period.eq(tier)&daily.policy.eq(name)].net_known.sum()
        null.append(dict(period=tier,policy=name,shuffle=task,actual_known=actual,mean=g.net.mean(),
                         lo=g.net.quantile(.025),hi=g.net.quantile(.975),ge_actual=g.net.ge(actual-1e-8).mean(),
                         mean_n=g.n.mean(),mean_unknown=g.unknown.mean()))
    pd.DataFrame(null).to_csv(dest/"random.csv",index=False)
    led=ledger.assign(hour_utc=np.floor(ledger.hour).astype(int))
    led.groupby(["period","policy","hour_utc"]).cash.agg(["size","count","sum","mean"]).to_csv(dest/"hours.csv")


if __name__=="__main__":
    main()
