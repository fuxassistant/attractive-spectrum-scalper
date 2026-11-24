"""Observe the completed 100ms quote, then truly pay sides at +200ms (reserved original slots)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from labels import HERE,RUN,DATA,NS
from assess import read,admit
sys.path.insert(0,str(RUN.parent/"gc_renko100_20261123/data"))
import build as raw
from evaluate import ci


def day_quotes(job):
    g,path=job
    observed=g.entry_ns.to_numpy()
    new=observed+NS//10
    end=g.support_end_ns.to_numpy()
    original=g.exit_ns.to_numpy()
    flip=g.flip_ns.to_numpy()
    deadline=observed+900*NS
    seen=(observed<=end)&~((flip>=0)&(flip<=observed))
    trigger=np.where((flip>=0)&(flip<deadline),np.maximum(flip,new),deadline)
    close=np.where(seen&(trigger+NS//10<=end),trigger+NS//10,-1)
    clocks=[observed,new,original,close]
    known=[observed<=end,seen&(new<=end),original>=0,close>=0]
    used=np.concatenate([c[m] for c,m in zip(clocks,known)])
    columns=["available_ns","bid_nano","ask_nano","valid","epoch"]
    filt=[("available_ns",">=",int(used.min()-5*NS)),("available_ns","<=",int(used.max()))]
    tape=pq.read_table(path,columns=columns,filters=filt,use_threads=False).to_pandas()
    t=tape.available_ns.to_numpy()
    assert np.all(t[1:]>=t[:-1])
    pairs=[]
    for clock,mask in zip(clocks,known):
        price=np.full((len(g),2),np.nan)
        pos=np.searchsorted(t,clock[mask],side="right")-1
        assert np.all(pos>=0)
        q=tape.iloc[pos]
        assert q.valid.all() and np.array_equal(q.epoch,g.loc[mask,"epoch"])
        age=clock[mask]-q.available_ns.to_numpy()
        assert (age>=0).all() and (age<=5*NS).all()
        price[mask]=q[["bid_nano","ask_nano"]].to_numpy()/NS
        pairs.append(price)
    e0,e1,x0,x1=pairs
    midpoint=e0.mean(1)
    np.testing.assert_allclose(midpoint,g.entry_mid,atol=1e-8,equal_nan=True)
    side=g.side.to_numpy()
    def returns(entry,exit_):
        long=exit_[:,0]-entry[:,1]; short=entry[:,0]-exit_[:,1]
        return np.where(side==1,long,short),np.where(side==1,short,long)
    old_f,old_i=returns(e0,x0)
    f,i=returns(e1,x1)
    np.testing.assert_allclose(old_f,g.f,atol=2e-5,equal_nan=True)
    np.testing.assert_allclose(old_i,g.i,atol=2e-5,equal_nan=True)
    return pd.DataFrame(dict(origin_id=g.origin_id,can_order=seen,close=close,df=f,di=i,
                             entry_bid=e1[:,0],entry_ask=e1[:,1],fill_mid=midpoint))


def rebuild():
    d=read()
    x=pd.read_parquet(DATA/"meta.parquet",columns=["origin_id","utc_date","epoch","support_end_ns","flip_ns"])
    d=d.merge(x,on="origin_id",validate="one_to_one").sort_values(["signal_ns","priority","origin_id"])
    selected=admit(d.signal_ns.to_numpy(),d.exit_ns.to_numpy(),np.ones(len(d),np.int8))
    test=d.fold_id.to_numpy()>=0
    np.testing.assert_array_equal(selected[test],d.common.to_numpy()[test])
    d=d[selected].copy()
    cat=raw.replay.source_catalog()
    jobs=[(g,Path(cat[k][0]["market"])/"quotes.parquet") for k,g in d.groupby("utc_date",sort=True)]
    parts=[]
    with ThreadPoolExecutor(max_workers=1) as pool:
        for j,p in enumerate(pool.map(day_quotes,jobs),1):
            parts.append(p)
            if j%50==0:print("actual delayed quote days",j,len(jobs),flush=True)
    d=d.merge(pd.concat(parts,ignore_index=True),on="origin_id",validate="one_to_one")
    d.to_parquet(HERE/"delayed_marks.parquet",index=False)
    return d


def score(d):
    d=d.sort_values("signal_ns").reset_index(drop=True)
    group=d.groupby(["base","session_bucket","side"]).ngroup().to_numpy()
    rank=lambda x: np.searchsorted([1e-5,.25,.75],x)
    str0=rank(d.stretch.to_numpy())
    str1=rank(d.gap_fill.to_numpy())
    pay=d[["df","di"]].to_numpy()
    valid=np.isfinite(pay).all(1)
    eligible=d.can_order.to_numpy()
    assert np.array_equal(valid,d.close>=0)
    fold=d.fold_id.to_numpy()
    predictions={}
    test=fold>=0
    for j in range(44):
        before=(fold<j)&valid
        now=fold==j
        assert d.loc[before,"close"].max()<d.loc[now,"signal_ns"].min()
        n=group.max()+1
        count=np.bincount(group[before],minlength=n)
        totals=np.zeros((n,2));np.add.at(totals,group[before],pay[before])
        prior=(totals+60*pay[before].mean(0))/(count[:,None]+60)
        for source,keys in [("mechanic_session",None),("signal_stretch",str0),("observed_gap",str1)]:
            if keys is None:est=prior[group[now]]
            else:
                bins=group*4+keys
                c=np.bincount(bins[before],minlength=4*n)
                total=np.zeros((n*4,2));np.add.at(total,bins[before],pay[before])
                est=(total[bins[now]]+60*prior[group[now]])/(c[bins[now],None]+60)
            a=np.where(est[:,0]>=est[:,1],1,-1)
            for rule,act in [("always",a),("positive_only",np.where(est.max(1)>0,a,0))]:
                buf=predictions.setdefault((source,rule),np.zeros(len(d),np.int8))
                buf[now]=act
    for name,action in [("follow",np.ones(len(d),np.int8)),("invert",-np.ones(len(d),np.int8)),
                        ("follow_only_if_gap_le_zero",np.where(str1==0,1,0)),
                        ("invert_only_if_gap_gt_zero",np.where(str1>0,-1,0))]:
        predictions[("control",name)]=action
    rows=[];weeks=[]
    for (source,rule),act in predictions.items():
        active=eligible&test&(act!=0);actual=active&valid
        money=np.where(act==1,pay[:,0],pay[:,1])
        observed=np.bincount(fold[actual],weights=money[actual],minlength=44)
        lo,hi=ci(observed)
        rows.append(dict(source=source,rule=rule,slots=test.sum(),allowed=(eligible&test).sum(),
            traded=active.sum(),known=actual.sum(),unknown=active.sum()-actual.sum(),net=observed.sum(),
            avg=observed.sum()/max(1,actual.sum()),positive_weeks=(observed>1e-6).sum(),lo=lo,hi=hi))
        for j,v in enumerate(observed):weeks.append(dict(source=source,rule=rule,fold=j,net=v))
    pd.DataFrame(rows).to_csv(HERE/"delayed_results.csv",index=False)
    pd.DataFrame(weeks).to_csv(HERE/"delayed_weeks.csv",index=False)
    print(pd.DataFrame(rows)[["source","rule","known","net"]].round(1).to_string(index=False),flush=True)


if __name__=="__main__":
    path=HERE/"delayed_marks.parquet"
    score(pd.read_parquet(path) if path.exists() else rebuild())
