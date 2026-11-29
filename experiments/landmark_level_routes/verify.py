import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.small_take_player.inputs import book
from .atlas_stats import joined
from .build import ARMS, OUT, MIN, read_all, week_of
from .learn import design
from .memory import snapshots
from .paths import LAT, NS


def raw_path(t,m,zones,now,end,center,side):
    i=t.searchsorted(now,"right")-1
    j=t.searchsorted(end,"left")
    following=np.flatnonzero(zones[i:j]!=zones[i])
    full=not len(following) and end-t[j-1]<=15*NS and end<=t[-1]
    j=i+following[0] if len(following) else j
    ts=np.maximum(t[i:j],now)
    z=(m[i:j]-10*center)*side
    hit=np.flatnonzero(z>=-10)
    if not len(hit):
        return (0 if full else -1,-1,-1,-1,-1,-1,-1,-1,-1)
    first=hit[0]
    if z[first]>10:
        return (-2,-1,-1,-1,-1,-1,-1,-1,-1)
    ix=np.flatnonzero(abs(z[first:])>=40)+first
    answer=int(z[ix[0]]<0) if len(ix) else -1
    decision=int(ts[ix[0]]) if len(ix) else -1
    region=z[first:]>=20
    starts=np.flatnonzero(region & ~np.r_[False,region[:-1]])+first
    stops=np.flatnonzero(region & ~np.r_[region[1:],False])+first+1
    acceptance=-1
    for a,b in zip(starts,stops):
        until=ts[b] if b<len(ts) else end if full else ts[-1]+1
        if ts[a]+30*NS<until:
            acceptance=int(ts[a]+30*NS)
            break
    retest=role=rt=-1
    if acceptance>=0:
        idx=np.flatnonzero((ts>=acceptance)&(z<=10))
        if len(idx):
            k=idx[0]
            retest=1 if z[k]>=-10 else -2
            if retest==1:
                rt=int(ts[k])
                exit_at=np.flatnonzero(abs(z[k:])>=40)+k
                role=int(z[exit_at[0]]>0) if len(exit_at) else -1
        elif full:
            retest=0
    accepted=1 if acceptance>=0 else 0 if full else -1
    return (1,answer,accepted,retest,role,int(ts[first]),decision,acceptance,rt)


def raw_audit(f):
    cols=["touch","reject","accepted","retest","new_role","touch_ns","reaction_ns","accept_ns","retest_ns"]
    counts={"routes":0,"executions":0,"timers":0}
    for day in ("2025-10-15","2026-01-14","2026-08-06","2026-09-04","2026-09-11","2026-09-22"):
        q=book(day)
        t=q.available_ns.to_numpy()
        b=q.bid_nano.to_numpy()//LAT
        a=q.ask_nano.to_numpy()//LAT
        good=q.valid.to_numpy()&(a>b)&(b>0)&q.bid_size.gt(0).to_numpy()&q.ask_size.gt(0).to_numpy()
        cuts=np.r_[True,(np.diff(t)>15*NS)|(np.diff(q.epoch)!=0)|(good[1:]!=good[:-1])]
        seg=np.where(good,cuts.cumsum(),-1)
        mid=a+b
        for _,slot in f[f.day.eq(day)].groupby("now"):
            for r in slot.sample(n=3,random_state=9083).itertuples():
                expected=raw_path(t,mid,seg,r.now,r.deadline,r.bin,r.side)
                actual=tuple(getattr(r,c) for c in cols)
                assert expected==actual,(day,r.rid,expected,actual)
                counts["routes"]+=1
                counts["timers"]+=int(r.accept_ns>=0)
                for arm in ARMS:
                    signal=getattr(r,arm+"_signal")
                    for mirror in (False,True):
                        method=arm+("_mirror" if mirror else "")
                        if getattr(r,method+"_status")<=0:
                            continue
                        side=r.side*(-1 if arm=="bounce" else 1)*(-1 if mirror else 1)
                        entry=signal+LAT
                        limit=min(signal+(30 if arm=="magnet" else 15)*MIN,r.deadline)
                        i=t.searchsorted(entry,"right")-1
                        j=t.searchsorted(limit,"left")
                        paid=a[i] if side>0 else b[i]
                        liq=b if side>0 else a
                        cash=side*(liq[i:j]-paid)
                        goal=side*((r.mid20+side*(abs(r.bin*10-r.mid20)-10))/2.-paid) if arm=="magnet" else 40
                        hit=np.flatnonzero((cash>=goal)|(cash<=(-40 if arm=="magnet" else -20)))
                        trigger=max(entry,t[i+hit[0]]) if len(hit) else limit
                        due=trigger+LAT
                        fill=t.searchsorted(due,"right")-1
                        assert due==getattr(r,method+"_end") and seg[fill]==seg[i] and seg[i]>=0
                        assert abs(side*(liq[fill]-paid)/10.-getattr(r,method+"_cash"))<1e-8
                        counts["executions"]+=1
    return counts


def prefix_audit(f):
    day="2026-09-11"
    cutoff=int(f.loc[f.day.eq(day),"now"].drop_duplicates().iloc[6])
    first=(pd.Timestamp(week_of(day))-pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    g=f[f.day.ge(first)&f.now.le(cutoff)].copy()
    g.loc[g.now.eq(cutoff),["touch","reject","accepted"]]=[0,-1,-1]
    birth=read_all("births").query("day >= @first and published <= @cutoff")
    x,_=snapshots(g,birth)
    last=x[x.rid.isin(g[g.now==cutoff].rid)]
    want=f.set_index("rid").loc[last.rid]
    pd.testing.assert_frame_equal(last.drop(columns="rid").reset_index(drop=True),
                                  want[last.columns.drop("rid")].reset_index(drop=True),check_dtype=False)
    models=joblib.load(OUT/"models.joblib")
    forecasts=pd.read_parquet(OUT/"forecasts.parquet").set_index("rid")
    sub=f.sample(800,random_state=704).sort_values("rid")
    x=design(f)
    for key,model in models.items():
        name,target=key.split("_",1)
        data=x[name].loc[sub.index]
        score=model.predict(data) if target in ARMS else model.predict_proba(data)[:,1]
        np.testing.assert_allclose(score,forecasts.loc[sub.rid,key],atol=1e-12)
    return dict(prefix_rows=len(last),forecast_scores=len(sub)*len(models))


if __name__=="__main__":
    f=joined()
    with threadpool_limits(limits=2):
        report=dict(**raw_audit(f),**prefix_audit(f))
    (OUT/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report)
