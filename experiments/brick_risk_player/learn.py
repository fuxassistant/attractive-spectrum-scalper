"""Train an additive directional score and a separate trailing-cash activity gate."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge

from .build import OUT, KEY, dates, frames

PAIR=["day","bank","id"]
BASE=["relative","side","is_range","scale","family3","hour","sin_hour","cos_hour","next_minutes",
      "spread","vw5","vw30","vwap_day","day_range","day_pos","prev_vwap","prev_edge","prev_range",
      "prev_coverage","prev_ahead","prev_behind","trend180","trend60","range60","re100_side",
      "re500_side","re100_age","re500_age","ahead_dist","back_dist"]
ACTIVITY=["burst","rate5","wide","dwell","wiggle_eff","local_qty","book_imb","print_rate"]
LOCAL=[f"{pos}_{w}_{v}" for pos in ("ahead","back") for w in ("recent","older")
       for v in ("dwell","rate","wide","visits","response","mature")]
STORIES=["after_cross","after_retreat","toward_level","trend_open","range_center","countertrend","mixed"]
FULL=BASE+ACTIVITY+LOCAL+["on_published","back_cross30","back_retreat30","hot_back","hot_ahead",
                          "cross_hot","retreat_hot","headwind"]+STORIES


def read(name):
    return pd.concat([pd.read_parquet(OUT/"days"/d/(name+".parquet")) for d in dates()],ignore_index=True)


def split(day):
    return np.select([day<"2026-07-01",day<"2026-08-01",day<="2026-09-01",day<"2026-09-21"],
                     ["fit","july","archive","sep_early"],default="sep_late")


def feature_frame():
    f=pd.concat([frames(d) for d in dates()],ignore_index=True).merge(read("x"),on=KEY,validate="one_to_one")
    f["part"]=split(f.day)
    f["eligible"]=f.signal_ok & f.context_ok
    f["is_range"]=f.bank.eq("range").astype(float)
    f["sin_hour"]=np.sin(f.hour*2*np.pi/24)
    f["cos_hour"]=np.cos(f.hour*2*np.pi/24)
    for name in ("ahead","back"):
        supplied=f[name+"_pub"].gt(0)
        assert (f.loc[supplied,name+"_pub"]<=f.loc[supplied,"signal_ns"]).all()
    return f.sort_values(PAIR+["relative"],ascending=[True,True,True,False]).reset_index(drop=True)


def stories(f):
    train=f.part.eq("fit") & f.eligible & f.relative.eq(1)
    rates=pd.concat([f.loc[train & f[n+"_pre30_dwell"].ge(5) & f[n+"_pre30_visits"].ge(3),
                           n+"_pre30_rate"] for n in ("ahead","back")])
    hot=float(rates.quantile(.75))
    for n in ("ahead","back"):
        f["hot_"+n]=(f[n+"_pre30_rate"].ge(hot)&f[n+"_pre30_dwell"].ge(5)&f[n+"_pre30_visits"].ge(3)).astype(int)
    cross=f.back_cross30.eq(1)&f.back_dist.le(2)
    retreat=f.back_retreat30.eq(1)&f.back_dist.le(2)
    trend=f.trend180.gt(0)&f.re100_side.eq(1)
    toward=trend&f.ahead_dist.between(.5,4)
    rotation=f.is_range.eq(1)&f.relative.eq(1)
    f["story"]=np.select([cross,retreat,rotation,toward,trend,f.trend180.lt(0)],
                         STORIES[:2]+["range_center","toward_level","trend_open","countertrend"],default="mixed")
    for story in STORIES:
        f[story]=f.story.eq(story).astype(float)
    f["cross_hot"]=cross*f.hot_back
    f["retreat_hot"]=retreat*f.hot_back
    f["headwind"]=f.hot_ahead*f.ahead_dist.le(1)*trend
    return hot


def label8(y):
    hit=y.hit8_ns.gt(0)
    stop=y.stop4_ns.gt(0)
    resolved=hit | stop | y.status.isin(["complete","session_cap","time_cap"])
    return (hit & (~stop | y.hit8_ns.lt(y.stop4_ns))).astype(float).where(resolved)


def transform(f, cols, train):
    a=f[cols].astype(float)
    known=a.loc[train]
    med=known.median().fillna(0)
    lo,hi=known.quantile(.005).fillna(0),known.quantile(.995).fillna(0)
    # Preserve rare 0/1 flags; their mass can be below the quantile cutoff.
    binary=known.min().ge(0)&known.max().le(1)
    lo[ binary]=known.min()[binary]; hi[binary]=known.max()[binary]
    v=a.fillna(med).clip(lo,hi,axis=1)
    missing=list(known.columns[known.isna().any()])
    v=pd.concat([v,a[missing].isna().astype(float).add_suffix("_missing")],axis=1)
    center=v[train].mean(); sd=v[train].std(ddof=0).replace(0,1)
    return (v-center)/sd,dict(median=med.to_dict(),floor=lo.to_dict(),ceiling=hi.to_dict(),
                               missing=missing,center=center.to_dict(),sd=sd.to_dict())


def main(features=None, dest=OUT):
    f=feature_frame() if features is None else features
    hot=stories(f)
    o=read("oracle")
    y=o[o.horizon=="90m"].copy()
    y["success8"]=label8(y)
    a=read("arms").query("arm=='trail4'")
    f=f.merge(y[KEY+["success8"]],on=KEY,validate="one_to_one").merge(
        a[KEY+["cash"]],on=KEY,validate="one_to_one")
    assert (f.relative.values[::2]==1).all() and (f.relative.values[1::2]==-1).all()
    fit=f.part.eq("fit") & f.eligible
    models={}
    explain=[]
    for model,cols in (("geometry",BASE),("tape",BASE+ACTIVITY),("full",FULL)):
        x,prep=transform(f,cols,fit)
        ix=fit & f.success8.notna()
        classifier=LogisticRegression(C=.2,max_iter=1000).fit(x[ix],f.success8[ix])
        ix=fit & f.cash.notna()
        money=Ridge(alpha=200).fit(x[ix],f.cash[ix])
        dc=x.to_numpy()*classifier.coef_[0]
        mc=x.to_numpy()*money.coef_
        logits=classifier.intercept_[0]+dc.sum(axis=1)
        pp=expit(logits)
        cash=money.intercept_+mc.sum(axis=1)
        np.testing.assert_allclose(pp,classifier.predict_proba(x)[:,1],rtol=1e-10)
        np.testing.assert_allclose(cash,money.predict(x),atol=1e-10)
        f["p_"+model]=pp
        f["ev_"+model]=cash
        chosen=np.where(pp[::2]>=pp[1::2],1,-1)
        f["best_"+model]=np.repeat(chosen,2)
        top=f.relative.eq(f["best_"+model])
        cut=max(0.,float(f.loc[top & f.part.eq("july") & f.eligible,"ev_"+model].quantile(.75)))
        f["request_"+model]=top & f.eligible & f["ev_"+model].gt(cut)
        models[model]=dict(preprocessing=prep,features=cols,direction_weights=dict(zip(x,classifier.coef_[0])),
                           cash_weights=dict(zip(x,money.coef_)),direction_intercept=classifier.intercept_[0],
                           cash_intercept=money.intercept_,cash_cut=cut,hot_log_rate=hot)
        if model=="full":
            # Direction drivers compare long and short at the same instant. Common market
            # conditions cancel. Cash drivers compare that side against its intercept.
            diff=(dc.reshape(-1,2,len(x.columns))-dc.reshape(-1,2,len(x.columns))[:,::-1,:]).reshape(dc.shape)
            np.testing.assert_allclose(diff.sum(axis=1),(logits.reshape(-1,2)-logits.reshape(-1,2)[:,::-1]).ravel(),atol=1e-10)
            names=x.columns.to_numpy()
            for kind,vals in (("side",diff),("value",mc)):
                order=np.argsort(-np.abs(vals),axis=1)[:,:3]
                for j in range(3):
                    f[f"{kind}_driver{j+1}"]=names[order[:,j]]
                    f[f"{kind}_effect{j+1}"]=np.take_along_axis(vals,order[:,j:j+1],axis=1)[:,0]
            for name,weights in (("log_odds",classifier.coef_[0]),("cash",money.coef_)):
                explain.extend(dict(head=name,feature=k,weight=v,mean=float(prep["center"][k]),
                                    sd=float(prep["sd"][k])) for k,v in zip(x,weights))
    f["reason"]=np.select([~f.eligible,~f.relative.eq(f.best_full),f.ev_full.le(models["full"]["cash_cut"])],
                          ["missing_signal","other_direction","below_cash_gate"],default="enter")
    # Predictions and explanations can be inspected separately from any teacher value.
    dest.mkdir(parents=True,exist_ok=True)
    f.drop(columns=["cash","success8"]).to_parquet(dest/"decisions.parquet",index=False,compression="zstd")
    (dest/"models.json").write_text(json.dumps(models,indent=2,allow_nan=False),encoding="utf8")
    pd.DataFrame(explain).to_csv(dest/"weights.csv",index=False)


if __name__=="__main__":
    main()
