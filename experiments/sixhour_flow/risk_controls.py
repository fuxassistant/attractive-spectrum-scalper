"""Attribute the width and the exposure of the q80 adverse-excursion rule at common slots."""
import numpy as np
import pandas as pd
from .features import OUT
from .event_models import read
from .models import partition,TRAIN_END
from .evaluate import ledger,weeks
from .attribution import interval


def draw_width(stamps,salt,probs):
    x=stamps.astype("uint64")^np.uint64(salt)
    x^=x>>np.uint64(30);x*=np.uint64(0xbf58476d1ce4e5b9)
    x^=x>>np.uint64(27);x*=np.uint64(0x94d049bb133111eb);x^=x>>np.uint64(31)
    uniform=(x>>np.uint64(11)).astype(float)/(2.**53)
    return 1+np.sum(uniform[:,None]>=probs[:,:3],axis=1)


def run():
    f=pd.read_parquet(OUT/"risk_decisions.parquet").sort_values("decision_ns").reset_index(drop=True)
    base=read();cuts=np.quantile(base.loc[base.date<TRAIN_END,"unit"],[.25,.75])
    f["unit_bin"]=np.searchsorted(cuts,f.unit)
    probs=np.zeros((len(f),4));unique=sorted(f.date.unique())
    for j,d in enumerate(unique):
        before=(f.date<d)&(f.date>=unique[max(0,j-40)])
        for (ph,ub),ids in f[f.date==d].groupby(["phase","unit_bin"]).groups.items():
            hist=f[before&(f.phase==ph)&(f.unit_bin==ub)]
            if len(hist)<30:hist=f[before&(f.phase==ph)]
            p=np.bincount(hist.flow_80,minlength=5)[1:] if len(hist) else np.array([0,1,0,0])
            probs[ids,:]=p.cumsum()/sum(p)
    cash=f[[f"stop{k}_cash" for k in range(1,5)]].to_numpy()
    f["support"]=np.where(np.isfinite(cash).all(axis=1),0.,np.nan)
    f["until"]=np.maximum(f.y_deadline,f.decision_ns+350_000_000)+350_000_000
    _,slots=ledger(f,f["rank"].to_numpy(),"support","until",unique)
    ix=f.set_index("uid").index.get_indexer(slots.uid);g=f.iloc[ix].reset_index(drop=True);c=cash[ix]
    k=g.flow_80.to_numpy();size=np.minimum(1.,2./k);ones=np.ones(len(g));two=np.full(len(g),2);four=np.full(len(g),4)
    policies={"flow_width_flow_size":(k,size),"flow_width_one":(k,ones),"two_flow_size":(two,size),
              "four_flow_size":(four,size),"two_one":(two,ones),"four_half":(four,.5*ones),
              "phase_width_flow_size":(g.session_80.to_numpy(),size),"unit_width_flow_size":(g.unit_80.to_numpy(),size)}
    for seed in range(64):
        mix=draw_width(g.decision_ns.to_numpy(),831037+193*seed,probs[ix])
        policies[f"historical_draw_{seed:02}"]=(mix,np.minimum(1.,2./mix))
    records=[];wkrows=[];daynet={}
    for name,(width,amount) in policies.items():
        val=amount*c[np.arange(len(width)),width-1]
        df=pd.DataFrame(dict(date=g.date,net=val,known=np.isfinite(g.support)))
        agg=df.groupby("date").agg(net=("net","sum"),ok=("known","all"),attempts=("net","size")).reindex(unique)
        agg["net"]=agg.net.fillna(0.);agg["attempts"]=agg.attempts.fillna(0)
        agg["unknown"]=agg.ok.eq(False);agg["net"]=agg.net.where(~agg.unknown)
        agg["split"]=[partition(d) for d in agg.index];agg=agg.reset_index();daynet[name]=agg.net.to_numpy()
        for split,sub in agg.groupby("split"):
            w=weeks(sub);v=w.net.dropna();wkrows.append(w.reset_index().assign(model=name,split=split))
            which=g.date.map(partition).eq(split).to_numpy();shares=np.bincount(width[which],minlength=5)[1:]/max(1,which.sum())
            row=dict(model=name,split=split,n=len(sub),attempts=sub.attempts.sum(),known=len(v),med=v.median(),total=sub.net.sum(),
                     positive=sum(v>1e-8),negative=sum(v<-1e-8),five_med=w.loc[w.n_days==5,"net"].median(),
                     mean_size=np.mean(amount[which]),mean_width=np.mean(width[which]))
            row.update({f"share{k+1}":v for k,v in enumerate(shares)});records.append(row)
    scores=pd.DataFrame(records);scores.to_csv(OUT/"risk_width_controls.csv",index=False)
    wk=pd.concat(wkrows);wk.to_csv(OUT/"risk_width_weeks.csv",index=False)
    diffs=[]
    for split,part in wk.groupby("split"):
        piv=part.pivot(index="week",columns="model",values="net").dropna()
        if not len(piv):continue
        real=piv.flow_width_flow_size
        for ctrl in policies:
            if ctrl.startswith("historical_draw"):continue
            d=real-piv[ctrl];ll,hh,ml,mh=interval(d)
            diffs.append(dict(split=split,control=ctrl,weeks=len(d),mean_delta=d.mean(),median_delta=d.median(),pos=(d>1e-8).sum(),
                              lo=ll,hi=hh,loo_mean_min=ml,loo_mean_max=mh))
        random=[c for c in policies if c.startswith("historical_draw")]
        rank=piv[random].median();r=real.median()
        diffs.append(dict(split=split,control="64_hist_draws",weeks=len(piv),real_median=r,
                          draw_median05=rank.quantile(.05),draw_median50=rank.median(),draw_median95=rank.quantile(.95),
                          equal_or_better=(rank>=r-1e-8).sum()))
    pd.DataFrame(diffs).to_csv(OUT/"risk_width_paired.csv",index=False)


if __name__=="__main__":run()
