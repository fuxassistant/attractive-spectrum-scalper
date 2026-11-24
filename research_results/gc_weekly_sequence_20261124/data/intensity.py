"""Causal unique Renko publication intensity versus time to form the current brick series."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ARCH=HERE.parent.parent
MIN=60_000_000_000
KEY=["date","symbol","epoch","segment_start"]
COUNT=[f"intensity_{h}" for h in [5,30,120]]
SUPPORT=[f"coverage_{h}" for h in [5,30,120]]


def observations(meta):
    raw=pd.read_parquet(ARCH/"gc_session_trend_20261124/data/opportunities.parquet",columns=[
        "origin_id","date","symbol","epoch","segment_start","signal_ns","x_run_seconds"])
    banks={key:np.unique(g.signal_ns) for key,g in raw.groupby(KEY,sort=False)}
    out=meta.merge(raw[["origin_id","x_run_seconds"]],on="origin_id",sort=False,validate="one_to_one")
    for key,g in out.groupby(KEY,sort=False):
        prior=banks[key]
        t=g.signal_ns.to_numpy()
        before=prior.searchsorted(t,side="left")
        assert np.array_equal(prior[before],t)
        age=(t-g.segment_start.to_numpy())/MIN
        for h in [5,30,120]:
            start=prior.searchsorted(t-h*MIN,side="left")
            count=before-start
            awake=np.minimum(h,age)
            out.loc[g.index,f"n{h}"]=count.astype(int)
            out.loc[g.index,f"coverage_{h}"]=awake/h
            out.loc[g.index,f"intensity_{h}"]=np.log1p(count/np.maximum(1.,awake))
    for row in out.sample(214,random_state=130).itertuples():
        key=tuple(getattr(row,k) for k in KEY)
        for h in [5,30,120]:
            ticks=banks[key]
            assert np.sum((ticks>=row.signal_ns-h*MIN)&(ticks<row.signal_ns))==getattr(row,f"n{h}")
    return out


def learner(train,test,target,columns,offset=None):
    y=train[target].to_numpy()
    # Numerical Newton updates with L2=10 on all coefficients, including the
    # prior-offset intercept. All feature scale parameters come from this fit only.
    if columns:
        tx=train[columns].to_numpy(float);vx=test[columns].to_numpy(float)
        center=np.nanmean(tx,axis=0);scale=np.nanstd(tx,axis=0)
        scale=np.where(np.isfinite(scale)&(scale>1e-6),scale,1.)
        tx=np.nan_to_num((tx-center)/scale,nan=0).clip(-5,5)
        vx=np.nan_to_num((vx-center)/scale,nan=0).clip(-5,5)
    else:tx=np.empty((len(train),0));vx=np.empty((len(test),0))
    tx=np.column_stack([np.ones(len(tx)),tx]);vx=np.column_stack([np.ones(len(vx)),vx])
    if offset:
        fixed=logit(train[offset].to_numpy(float).clip(1e-5,1-1e-5))
        future=logit(test[offset].to_numpy(float).clip(1e-5,1-1e-5))
    else:
        rate=(y.sum()+1)/(len(y)+2)
        fixed=np.full(len(y),logit(rate));future=np.full(len(vx),logit(rate))
    b=np.zeros(tx.shape[1])
    penalty=10*np.eye(len(b))
    for _ in range(15):
        p=expit(fixed+tx@b)
        h=tx.T@((p*(1-p))[:,None]*tx)+penalty
        step=np.linalg.solve(h,tx.T@(y-p)-penalty@b).clip(-.75,.75)
        b+=step
        if max(np.abs(step))<1e-6:break
    return expit(future+vx@b)


def main():
    m=pd.read_parquet(HERE/"meta.parquet")
    a=np.load(HERE/"arrays.npz");d=observations(m)
    np.testing.assert_array_equal(m.origin_id,d.origin_id)
    d["y"]=a["y_break"];d["direction"]=a["y_dir"][:,1];d["p"]=a["p_break"]
    d["raw_logit"]=logit(d.p.clip(1e-5,1-1e-5))
    d["base_key"]=d.scale.astype(int).astype(str)+d.family
    names={"base_rate":[],"run_seconds":["x_run_seconds"],"intensity":[*COUNT,*SUPPORT],
           "intensity_run":["x_run_seconds",*COUNT,*SUPPORT],"intensity_run_p":["x_run_seconds",*COUNT,*SUPPORT,"raw_logit"]}
    folds=json.loads((HERE/"folds.json").read_text())
    with threadpool_limits(1):
        for w in folds:
            train=d.iloc[:w["train_stop"]]
            test=d.iloc[w["test_start_idx"]:w["test_stop"]]
            for group,s in test.groupby("base_key"):
                sub=train[train.base_key==group]
                for task in ["y","direction"]:
                    observed=sub.dropna(subset=[task])
                    for lab,columns in names.items():
                        # p source is only a feature for this ablation; its missing warmup
                        # is explicitly removed in its tiny October interval.
                        tr=observed.dropna(subset=["p"]) if lab.endswith("_p") else observed
                        d.loc[s.index,task+"_"+lab]=learner(tr,s,task,columns)
                recent=sub[(sub.signal_ns>=test.signal_ns.min()-28*24*60*MIN)&sub.y.notna()&sub.p.notna()]
                for lab,columns in [("recent_offset",[]),("recent_run",["x_run_seconds"]),
                                     ("recent_intensity",[*COUNT,*SUPPORT]),("recent_both",["x_run_seconds",*COUNT,*SUPPORT])]:
                    if len(recent)<4:
                        d.loc[s.index,"y_"+lab]=s.p
                    else:d.loc[s.index,"y_"+lab]=learner(recent,s,"y",columns,offset="p")
    outer=d[d.fold_id>=0].copy()
    ledger=pd.read_parquet(HERE.parent/"evaluation/ledger.parquet",columns=["origin_id","common","follow","opp","week"])
    outer=outer.merge(ledger.drop(columns="follow"),on="origin_id",validate="one_to_one")
    rows=[];money=[]
    for scope,pop in [("all_fixed",outer),("common",outer[outer.common])]:
        for task in ["y","direction"]:
            scores=[k for k in d if k.startswith(task+"_")]+(["p"] if task=="y" else [])
            for score in scores:
                g=pop.dropna(subset=[task,score])
                assert len(g)==pop[task].notna().sum()
                auc=roc_auc_score(g[task],g[score])
                weeks=[roc_auc_score(h[task],h[score]) for _,h in g.groupby("week") if h[task].nunique()==2]
                rows.append(dict(scope=scope,task=task,score=score,n=len(g),auc=auc,
                    equal_week_auc=np.mean(weeks),brier=np.mean((g[score]-g[task])**2),mean_p=g[score].mean(),actual=g[task].mean()))
                if scope=="common" and task=="direction":
                    for threshold in [.5,.55]:
                        choice=np.select([pop[score]>=threshold,pop[score]<=1.-threshold],[1,-1],default=0)
                        net=np.select([choice==1,choice==-1],[pop.follow,pop.opp],default=0.)
                        known=pop.follow.notna().to_numpy()
                        money.append(dict(score=score,threshold=threshold,known_traded=(known&(choice!=0)).sum(),net=np.sum(net[known])))
    pd.DataFrame(rows).to_csv(HERE/"intensity_skill.csv",index=False)
    pd.DataFrame(money).to_csv(HERE/"intensity_cash.csv",index=False)
    keep=["origin_id","fold_id","date","n5","n30","n120",*COUNT,*SUPPORT,"x_run_seconds",*[k for k in d if k.startswith(("y_","direction_"))]]
    outer[keep].to_parquet(HERE/"intensity_oof.parquet",index=False)
    print(pd.DataFrame(rows).query("scope=='all_fixed'")[["task","score","auc","equal_week_auc","brier"]].round(4).to_string(index=False))


if __name__=="__main__":main()
