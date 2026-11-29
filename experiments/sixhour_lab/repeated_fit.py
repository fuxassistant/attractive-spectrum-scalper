"""Day-balanced action-value regression on repeated price-level encounters."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from numba import njit
from threadpoolctl import threadpool_limits
from .repeated import ARMS
from .weekly import OUT,scores
from .profile_fit import SPLITS

BASE={"remaining":90,"spread":1,"offset":2,"side":1,"range5":6,"range30":12}
SHAPE={"signed_eff_5":1,"signed_eff_30":1,"local_ordinal":2,"overshoot_change":4,
    "previous_peak":5,"same_face":1,"duration_since":5,"cadence_ratio":2}
FEEDBACK={prefix+clock+"_"+what:scale for prefix in ("market_","place_")
    for clock in ("fast","session") for what,scale in (("side",1),("value",1),("support",2))}


def inputs(frame,feature):
    spec=dict(BASE)
    if feature!="geometry": spec.update(SHAPE)
    if feature=="feedback": spec.update(FEEDBACK)
    cols=[np.ones(len(frame))]
    for k,scale in spec.items():
        z=frame[k].to_numpy(dtype=float)/scale
        cols.append(np.nan_to_num(z).clip(-6,6))
        if k in SHAPE: cols.append(np.isnan(z).astype(float))
    for kind in ("low","high","dwell"):
        cols.append(frame.kind.eq(kind).to_numpy(dtype=float))
    for phase in ("London","Overlap","NY"):
        cols.append(frame.phase.eq(phase).to_numpy(dtype=float))
    return np.ascontiguousarray(np.array(cols).T)


class Panel:
    def __init__(self,g,calendar,feature):
        self.g=g
        self.days=pd.DatetimeIndex(calendar)
        self.per=np.searchsorted(self.days.to_numpy(),pd.to_datetime(g.day).to_numpy())
        self.x=inputs(g,feature)
        self.y=g[list(ARMS)].to_numpy()
        self.ends=g[[a+"_end" for a in ARMS]].to_numpy(dtype=np.int64)
        self.clock=g.ns.to_numpy()
        d,k=len(calendar),self.x.shape[1]
        self.xx=np.zeros((d,4,k,k))
        self.xy=np.zeros((d,4,k,2))
        for day in np.unique(self.per):
            block=self.per==day
            for arm in range(4):
                valid=block&np.isfinite(self.y[:,arm])
                n=valid.sum()
                if n==0: continue
                x=self.x[valid]
                y=self.y[valid,arm]
                # Each observed date contributes one unit of weight, independent of traffic.
                self.xx[day,arm]=x.T@x/n
                self.xy[day,arm]=x.T@np.stack([y,y>0],axis=1)/n

    def partitions(self,clock):
        days=self.days
        test=days>=pd.Timestamp("2026-04-01")
        if clock=="frozen":
            yield np.flatnonzero(~test),np.flatnonzero(test[self.per])
            return
        keys=days if clock=="daily" else days.to_period("W-SUN").start_time
        for key in np.unique(keys[test]):
            on=test&(keys==key)
            begin=days[on].min()
            prev=(days<begin)&(days>=begin-pd.Timedelta(days=84))
            yield np.flatnonzero(prev),np.flatnonzero(on[self.per])

    def forecast(self,parts,weights):
        prediction=np.full((len(self.g),4,2),np.nan)
        regularizer=np.eye(self.xx.shape[-1])*2.
        regularizer[0,0]=.02
        for hist,new in parts:
            h=weights[hist]
            h=h*len(hist)/h.sum()
            xx=np.einsum("i,iajk->ajk",h,self.xx[hist])
            xy=np.einsum("i,iajk->ajk",h,self.xy[hist])
            beta=np.linalg.solve(xx+regularizer[None],xy)
            prediction[new]=np.einsum("ij,ajk->iak",self.x[new],beta)
        return prediction


@njit(cache=True)
def account(per,clock,y,end,actions,days):
    net=np.zeros(days)
    count=np.zeros(days,dtype=np.int64)
    free=-1
    previous=-1
    for i in range(len(actions)):
        day=per[i]
        if day!=previous:
            previous=day
            free=-1
        arm=actions[i]
        if arm<0 or clock[i]<free:
            continue
        count[day]+=1
        net[day]+=y[i,arm]
        free=end[i,arm] if np.isfinite(y[i,arm]) else np.iinfo(np.int64).max
    return net,count


def policies(pred,full):
    pay=pred[:,:,0]
    win=pred[:,:,1]
    valid=np.isfinite(pay).all(axis=1)
    def gate(idx,test):
        return np.where(valid&test,idx,-1)
    i=pay.argmax(axis=1)
    j=win.argmax(axis=1)
    yield "positive_pay",gate(i,pay.max(axis=1)>0)
    if full:
        yield "always_best_pay",gate(i,True)
        yield "majority_wins",gate(j,win.max(axis=1)>.5)
        yield "always_best_win",gate(j,True)
        for n,arm in enumerate(ARMS): yield arm,gate(n,True)


def fit_one(panel,parts,weights,full):
    pred=panel.forecast(parts,weights)
    records=[]
    ledger=[]
    for name,choice in policies(pred,full):
        cash,orders=account(panel.per,panel.clock,panel.y,panel.ends,choice,len(panel.days))
        for split,start,stop in SPLITS:
            mask=(panel.days>=start)&(panel.days<=stop)
            s=pd.Series(cash[mask],index=panel.days[mask])
            n=pd.Series(orders[mask],index=s.index)
            if full:
                rows=scores(s,n)
                ledger.append(pd.DataFrame(dict(day=s.index,pnl=s.to_numpy(),orders=n.to_numpy(),
                    policy=name,split=split)))
            else:
                # Repeated fits only need the primary weekly and activity quantities.
                group=s.groupby(s.index.to_period("W-SUN"))
                week=group.sum().where(group.count()==group.size())
                rows=dict(week_median=week.median(),observed_weeks=week.count(),settled=s.sum(),
                    orders=n.sum(),activity2=(n>=2).sum(),worst_day=s.min(),win_weeks=(week>0).sum())
            records.append(dict(policy=name,split=split,**rows))
    return records,ledger,pred


def run(stage,feature,clock,replicates,until):
    target=OUT/"repeat_models"
    target.mkdir(exist_ok=True)
    key=f"{stage}_{feature}_{clock}"
    f=pd.read_parquet(OUT/"repeated.parquet").query("stage==@stage").sort_values(["ns","id"])
    days=pd.read_csv(OUT.parent/"session_poi_profile/sessions.csv").day.sort_values()
    panel=Panel(f,days,feature)
    parts=list(panel.partitions(clock))
    rows,ledger,pred=fit_one(panel,parts,np.ones(len(days)),True)
    pd.DataFrame(rows).to_csv(target/(key+"_scores.csv"),index=False)
    pd.concat(ledger).to_parquet(target/(key+"_daily.parquet"),index=False)
    forecasts=f[["id","day","ns"]].copy()
    for n,arm in enumerate(ARMS):
        forecasts[arm+"_pay"]=pred[:,n,0]
        forecasts[arm+"_win"]=pred[:,n,1]
    forecasts.to_parquet(target/(key+"_pred.parquet"),index=False)
    bootfile=target/(key+"_refits.csv")
    start=int(pd.read_csv(bootfile).replicate.max()+1) if bootfile.exists() else 0
    weeks=((panel.days.to_period("W-SUN").start_time-panel.days[0].to_period("W-SUN").start_time).days//7).to_numpy()
    for seed in range(start,replicates):
        if until is not None and datetime.now(timezone.utc)>=until: break
        block=[1,2,4][seed%3]
        rng=np.random.default_rng(101803+seed)
        offset=int(rng.integers(block))
        groups=(weeks+offset)//block
        weights=rng.exponential(size=groups.max()+1)[groups]
        records,_,_=fit_one(panel,parts,weights,False)
        df=pd.DataFrame(records).assign(replicate=seed,block_weeks=block)
        df.to_csv(bootfile,index=False,mode="a",header=not bootfile.exists())
    print(key,"finished",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--replicates",type=int,default=0)
    p.add_argument("--until",default=None)
    p.add_argument("--stage",nargs="+",default=["touch","leave"])
    p.add_argument("--feature",nargs="+",default=["geometry","shape","feedback"])
    p.add_argument("--clock",nargs="+",default=["weekly","frozen","daily"])
    args=p.parse_args()
    cutoff=datetime.fromisoformat(args.until) if args.until else None
    with threadpool_limits(limits=1):
        for stage in args.stage:
            for clock in args.clock:
                for feature in args.feature:
                    if cutoff and datetime.now(timezone.utc)>=cutoff: break
                    run(stage,feature,clock,args.replicates,cutoff)
