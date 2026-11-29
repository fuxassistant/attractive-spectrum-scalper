"""Distinguish ranking the sign of a nonzero rescue from forecasting incremental money."""
from pathlib import Path
import argparse
import json

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,save_json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits


OBS=["risk","target_left_r","live_age","live_adverse_r","relative_position","width_change","center_shift",
    "live_net_r","source_side","scale_s","target_frac","utc_sin","utc_cos"]


def safe_auc(truth,score,weight=None):
    return roc_auc_score(truth,score,sample_weight=weight) if len(np.unique(truth))==2 else np.nan


def fit_prior(meta,delta,fit,val):
    x=meta.copy()
    x["source_side"]=x.side
    xx=x[OBS].to_numpy(float)
    xx[:,0]=np.log(xx[:,0])
    xx[:,2]=np.log1p(xx[:,2])
    sc=StandardScaler().fit(xx[fit])
    z=np.nan_to_num(sc.transform(xx),nan=0.).clip(-8,8)
    w=T.session_weights(x.iloc[fit].date.to_numpy())
    mag=np.abs(delta[fit])
    ch=mag>1e-6
    t=delta[fit]>1e-6
    def prob(labels,train,weights):
        model=LogisticRegression(C=.25,max_iter=400,tol=1e-8,random_state=17)
        model.fit(z[fit][train],labels[train],sample_weight=weights[train])
        return model.predict_proba(z[val])[:,1]
    p=prob(t,ch,w)
    q=prob(t,ch,w*mag/max(mag[ch].mean(),1e-6))
    event=prob(ch,np.ones(len(ch),bool),w)
    absolute=np.maximum(.01,Ridge(alpha=100).fit(z[fit],mag,sample_weight=w).predict(z[val]))
    return pd.DataFrame(dict(prob_help_if_changed=p,usd_weighted_p=q,prob_change=event,delta_usd=(2*q-1)*absolute))


def metrics(meta,d,p,base,fold,arch):
    valid=np.isfinite(d)
    ch=valid&(np.abs(d)>1e-6)
    mass=np.abs(d[ch])
    sign=d[ch]>0
    rows=[]
    for name,score,weight,ref in [
        ("sign_if_changed",p.prob_help_if_changed.to_numpy()[ch],np.ones(ch.sum()),base["sign"]),
        ("money_weighted_sign",p.usd_weighted_p.to_numpy()[ch],mass,base["weighted"]),
        ("change_vs_no_change",p.prob_change.to_numpy()[valid],np.ones(valid.sum()),base["changed"])]:
        idx=valid if name=="change_vs_no_change" else ch
        truth=(np.abs(d[valid])>1e-6) if name=="change_vs_no_change" else sign
        err=(score-truth)**2
        priorerr=(ref-truth)**2
        block=meta.loc[idx,["date","scale_s","side","target_frac"]].reset_index(drop=True)
        block["t"]=truth
        block["p"]=score
        block["w"]=weight
        within=[]
        for key,group in block.groupby(["date","scale_s","side","target_frac"]):
            if len(group)>=6 and group.t.nunique()==2:
                within.append((key[0],safe_auc(group.t,group.p,group.w),len(group)))
        by=pd.DataFrame(within,columns=["date","auc","n"])
        inside=by.groupby("date").auc.mean() if len(by) else pd.Series(dtype=float)
        rows.append(dict(arch=arch,fold=fold,target=name,rows=len(truth),sessions=block.date.nunique(),observed=np.average(truth,weights=weight),
            predicted=np.average(score,weights=weight),prior=ref,auc=safe_auc(truth,score,weight),
            within_geometry_session_auc=inside.mean(),within_cells=len(by),within_sessions=len(inside),
            brier=np.average(err,weights=weight),brier_gain_vs_prior=np.average(priorerr-err,weights=weight)))
    economic=[]
    for name,arm in [("sign_more_likely",p.prob_help_if_changed.to_numpy()>.5),
        ("money_margin",p.delta_usd.to_numpy()>.03),("always_tight",np.ones(len(meta),bool))]:
        g=meta.loc[valid,["date"]].copy()
        g["d"]=np.where(arm[valid],d[valid],0)
        q=g.groupby("date").d.mean()
        changed=arm&ch
        positive=d[changed&(d>0)]
        negative=d[changed&(d<0)]
        economic.append(dict(arch=arch,fold=fold,policy=name,gate_rows=len(arm),known=valid.sum(),selected=arm.sum(),changed=changed.sum(),
            hit_rate=(d[changed]>0).mean() if changed.any() else np.nan,mean_winner=positive.mean() if len(positive) else np.nan,
            mean_loser=negative.mean() if len(negative) else np.nan,mean_net_delta=q.mean(),total_net_delta=g.d.sum()))
    return rows,economic


def run(root):
    out=root/"development_binary_calibration"
    out.mkdir(exist_ok=True)
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    cols=list(dict.fromkeys(KEY+["gate_ns"]+[k for k in OBS if k!="source_side"]))
    m=pd.concat([pd.read_parquet(root/"tapes"/d/"meta.parquet",columns=cols) for d in dates],ignore_index=True)
    raw=M.read_raw(m)
    _,known=M.targets(raw,m.risk.to_numpy())
    delta=raw[:,ORDERS.index("tight"),0]-raw[:,0,0]
    rows=[]
    cash=[]
    runs=[]
    with threadpool_limits(1):
      for fold,(a,b) in T.FOLDS.items():
        fit,_,val=T.split_indices(m,known,a,b,1)
        w=T.session_weights(m.iloc[fit].date.to_numpy())
        ch=np.abs(delta[fit])>1e-6
        prior=dict(changed=np.average(ch,weights=w),sign=np.average(delta[fit][ch]>0,weights=w[ch]),
            weighted=np.average(delta[fit][ch]>0,weights=w[ch]*np.abs(delta[fit][ch])))
        for arch in ["geometry_logistic","summary","cnn","gru","transformer"]:
            v=m.iloc[val].reset_index(drop=True)
            if arch=="geometry_logistic":
                p=fit_prior(m,delta,fit,val)
            else:
                models=[]
                for seed in [171,719,1381]:
                    c=T.model_config(arch,seed=seed,objective="usd_binary")
                    folder=root/"binary_cv"/(arch+"-"+M.signature(c))/fold
                    z=pd.read_parquet(folder/"blocked_advantage.parquet")
                    if not v[KEY].equals(z[KEY]):
                        raise ValueError("Binary forecasts not keyed to the same outer gates")
                    models.append(z[["prob_help_if_changed","usd_weighted_p","prob_change","delta_usd"]].to_numpy())
                p=pd.DataFrame(np.mean(models,axis=0),columns=["prob_help_if_changed","usd_weighted_p","prob_change","delta_usd"])
            diagnostics,economics=metrics(v,delta[val],p,prior,fold,arch)
            rows.extend(diagnostics)
            cash.extend(economics)
    pd.DataFrame(rows).to_csv(out/"sign_cash_calibration.csv",index=False)
    pd.DataFrame(cash).to_csv(out/"hit_rate_and_payoff.csv",index=False)
    save_json(out/"receipt.json",dict(status="COMPLETE",dates=dates,heldout_range=["2025-12-01","2026-03-01"],
        geometry_baseline=OBS,neural_seeds=[171,719,1381],note="Unweighted probability of help is conditional on changed money. The USD-weighted probability identifies expected net jointly with absolute payout. Within-cell AUC uses >=6 observations with both signs, then averages per session."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    run(p.parse_args().root)
