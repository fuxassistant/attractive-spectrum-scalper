"""Evaluate continuation/recoil predictions only once the first revisit has become visible."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .dataset import OUT, SNAP
from .direct_week import source
from .evaluate import summarize
from .train import Normalizer, geometry


def split_groups(cases, original):
    train=original.split.eq("train")
    q=dict(eff=float(original.loc[train,"eff"].median()),seconds=float(original.loc[train,"elapsed"].median()))
    v=cases[cases.contact_state.eq(1)&cases.id.isin(original.loc[train,"id"])]
    q["arrival_eff"]=float(v.route_step_eff.median())
    q["arrival_speed"]=float(v.route_usd_per_min.median())
    c=cases.merge(original[["id","split","eff","elapsed"]],on="id",validate="one_to_one")
    c["initial_strong"]=(c.eff>=q["eff"])&(c.elapsed<=q["seconds"])
    c["arrival_strong"]=(c.route_step_eff>=q["arrival_eff"])&(c.route_usd_per_min>=q["arrival_speed"])
    c["three_forward"]=c.consecutive_steps.ge(3)
    c["no_adverse"]=c.route_adverse.le(1.)
    c["late_switch"]=c.consecutive_steps.le(0)
    return c,q


def cluster_ci(g):
    days=g.assign(positive=g.status.eq(1),resolved=g.status.isin([1,2])).groupby("day")[["positive","resolved"]].sum()
    if not days.resolved.sum():return np.nan,np.nan
    rng=np.random.default_rng(14591)
    sampled=days.to_numpy()[rng.integers(0,len(days),(1500,len(days)))].sum(1)
    valid=sampled[:,1]>0
    return tuple(np.quantile(sampled[valid,0]/sampled[valid,1],[.025,.975]))


def census(c,p):
    bank=p.merge(c,on=["id","day"],validate="many_to_one")
    out=[]
    for (anchor,radius,split),g in bank.groupby(["anchor","radius","split"]):
        groups=dict(all=np.ones(len(g),bool),initial_strong=g.initial_strong,initial_other=~g.initial_strong)
        if anchor!="original":
            groups.update(arrival_strong=g.arrival_strong,arrival_other=~g.arrival_strong,
                          three_forward=g.three_forward,shorter_run=~g.three_forward,
                          three_and_strong=g.three_forward&g.arrival_strong,
                          no_adverse=g.no_adverse,earlier_deep_dip=~g.no_adverse,late_switch=g.late_switch)
        for cell,mask in groups.items():
            v=g[mask];n=len(v)
            if not n:continue
            cont=int(v.status.eq(1).sum());back=int(v.status.eq(2).sum());lo,hi=cluster_ci(v)
            out.append(dict(anchor=anchor,radius=radius,split=split,cell=cell,origins=n,days=v.day.nunique(),
                            continuation=cont,recoil=back,timeout=v.status.eq(0).sum(),unknown=v.status.lt(0).sum(),
                            continued_first=cont/(cont+back) if cont+back else np.nan,day_boot_lo=lo,day_boot_hi=hi,
                            mean_continue_cash=v.continuation.mean(),mean_recoil_cash=v.recoil.mean(),
                            pair_net=(v.recoil+v.continuation).mean(),cash_n=v.continuation.count()))
    pd.DataFrame(out).to_csv(OUT/"touch_race_census.csv",index=False)
    return bank


def matrix(g,feature,tr):
    direct=np.column_stack([g.remain,g.side,g.minutes,g.contact_minutes,g.contact_spread,g.overshoot])
    if feature=="geometry":
        raw=direct
    else:
        path=g[["route_seconds","route_favorable","route_adverse","forward_steps","back_steps",
                "consecutive_steps","route_switches","route_step_eff","route_usd_per_min","drift10",
                "eff10","drift60","eff60"]].copy()
        for k in ["route_seconds","route_favorable","route_adverse","forward_steps","back_steps","route_switches","route_usd_per_min"]:
            path[k]=np.log1p(path[k].clip(lower=0))
        raw=np.column_stack([direct,geometry(g),path])
        if feature=="market":
            raw=np.column_stack([raw,g[["touch_"+col for col in SNAP]]])
    raw=raw.astype("float32")
    return Normalizer(raw,tr).transform(raw)


def predict(g,x,ix,labels,base_cash=None):
    obs=ix[labels[ix]>=0]
    classifier=LogisticRegression(C=.1,max_iter=500)
    classifier.fit(x[obs],labels[obs])
    probability=np.zeros((len(g),3))
    probability[:,classifier.classes_]=classifier.predict_proba(x)
    y=g[["continuation","recoil"]].to_numpy()
    q=[]
    for j in range(2):
        observed=ix[np.isfinite(y[ix,j])]
        target=y[observed,j]
        if base_cash is not None:
            target=target-base_cash[observed,j]
        model=Ridge(alpha=100. if base_cash is None else 250.).fit(x[observed],target)
        q.append(model.predict(x)+(0. if base_cash is None else base_cash[:,j]))
    return probability,np.column_stack(q)


def account(g,mask,calendar,cap="Z"):
    v=g[mask!=0].copy()
    v["pnlZ"]=np.where(mask[mask!=0]>0,v.continuation,v.recoil)
    v["endZ"]=v.end
    return summarize(v,calendar,cap)


def quality(g,pr):
    obs=g.status.ge(0);y=g.loc[obs,"status"].astype(int).to_numpy()
    pr=pr[obs]
    resolve=y>0
    toward=pr[resolve,1]/np.maximum(1e-8,pr[resolve,1:].sum(1))
    cls=(y[resolve]==1).astype(float)
    return dict(n=len(y),resolved=resolve.sum(),base_rate=cls.mean(),probability=toward.mean(),
                auc=roc_auc_score(cls,toward) if len(np.unique(cls))==2 else np.nan,
                brier_first=np.mean((toward-cls)**2),brier_all=np.mean(((pr-np.eye(3)[y])**2).sum(1)))


def run():
    f,cal=source()
    c,threshold=split_groups(pd.read_parquet(OUT/"touch_prefixes.parquet"),f)
    p=pd.read_parquet(OUT/"touch_races.parquet")
    bank=census(c,p)
    data=(bank[bank.anchor.eq("edge")].merge(f.drop(columns=["signal","eff","elapsed"]),
        on=["id","day","split"],validate="many_to_one").sort_values(["signal","id"]).reset_index(drop=True))
    accounts=[];weeks=[];qs=[];scores=[];folds=[]
    for radius,gr in data.groupby("radius"):
        g=gr.reset_index(drop=True); labels=g.status.to_numpy()
        tr=np.flatnonzero(g.split.eq("train"))
        for feature in ["geometry","path","market"]:
            x=matrix(g,feature,tr)
            base_pr,base_q=predict(g,x,tr,labels)
            for schedule in ["frozen","weekly"]:
                future=g[g.split.ne("train")]
                week=pd.to_datetime(g.day).dt.to_period("W-SUN")
                key=pd.Series("all",index=g.index) if schedule=="frozen" else week
                q=np.zeros((len(g),2));pr=np.zeros((len(g),3))
                for w,group in future.groupby(key):
                    idx=group.index;start=group.signal.min()
                    if schedule=="weekly":
                        recent=np.flatnonzero(((week<w)&(week>=w-8)&(g.deadline+100_000_000<start)).to_numpy())
                    fit=recent if schedule=="weekly" and len(recent)>=35 else tr
                    if fit is tr:
                        prob,cash=base_pr,base_q
                    else:
                        prob,cash=predict(g,x,fit,labels,base_cash=base_q)
                    assert (g.deadline.iloc[fit]+100_000_000).max()<start
                    q[idx],pr[idx]=cash[idx],prob[idx]
                    folds.append(dict(radius=radius,feature=feature,schedule=schedule,group=str(w),rows=len(fit),
                                     first_signal=start,last_maturity=(g.deadline.iloc[fit]+100_000_000).max()))
                for split,sub in future.groupby("split"):
                    i=sub.index.to_numpy()
                    dates=cal.loc[cal.split.eq(split),"day"]
                    attr=dict(feature=feature,schedule=schedule,radius=radius,split=split)
                    qs.append(dict(**attr,**quality(sub,pr[i])))
                    pred=sub[["id","signal","day"]].copy().assign(**attr)
                    pred[["timeout","continue_first","recoil_first"]]=pr[i]
                    pred[["expected_continue","expected_recoil"]]=q[i]
                    scores.append(pred)
                    choice=np.where(q[i,0]>=q[i,1],1,-1);enter=q[i].max(1)>0.
                    actions=dict(q_wait=np.where(enter,choice,0),toward_same=enter.astype(int),
                                 recoil_same=-enter.astype(int),always_pick=choice)
                    if feature=="geometry" and schedule=="frozen":
                        actions.update(always_continue=np.ones(len(i),int),always_recoil=-np.ones(len(i),int),
                                       wait=np.zeros(len(i),int),strong_continue=sub.arrival_strong.astype(int).to_numpy(),
                                       strong_recoil=-sub.arrival_strong.astype(int).to_numpy(),
                                       three_continue=sub.three_forward.astype(int).to_numpy())
                    for rule,action in actions.items():
                        a,d,w=account(sub,action,dates)
                        accounts.append(dict(**attr,rule=rule,**a))
                        weeks.append(w.rename_axis("week").reset_index().assign(**attr,rule=rule))
    pd.DataFrame(accounts).to_csv(OUT/"touch_accounts.csv",index=False)
    pd.concat(weeks,ignore_index=True).to_csv(OUT/"touch_weekly.csv",index=False)
    pd.DataFrame(qs).to_csv(OUT/"touch_model_quality.csv",index=False)
    pd.DataFrame(folds).to_csv(OUT/"touch_model_folds.csv",index=False)
    pd.concat(scores,ignore_index=True).to_parquet(OUT/"touch_model_predictions.parquet",index=False)
    (OUT/"touch_thresholds.json").write_text(json.dumps(threshold,indent=2),encoding="utf8")


if __name__=="__main__":
    with threadpool_limits(limits=1):run()
