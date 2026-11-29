"""Transparent pre-March probe: pressure response versus pressure alone and alignment-preserving controls.

All lagged responses terminate by the observed gate. They are measurements of prices following earlier
observable flow, not identified market-participant intent or an intervention on traded order flow.
"""
import argparse
from pathlib import Path
import json
import warnings

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from .profit_sequence_data import DEST,SOURCE,KEY,PRICE,FLOW,STATIC,ORDERS,save_json
import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits


def mean(z):
    known=np.isfinite(z)
    return np.divide(np.nansum(z,axis=1),known.sum(axis=1),out=np.full(len(z),np.nan),where=known.sum(axis=1)>0)


def features(meta,seq,shift=False):
    col=lambda k:(PRICE+FLOW).index(k)
    fields={}
    for name in STATIC:
        fields["static_"+name]=meta[name].to_numpy()
    for secs in [30,90]:
        data=seq[:,-secs:]
        path=data[:,:,col("mid_vs_gate_r")].astype(float)
        returns=data[:,:,col("return_1s_r")]
        price_obs=mean(np.abs(returns))
        fields[f"price_activity_{secs}"]=price_obs
        fields[f"price_progress_{secs}"]=path[:,-1]-path[:,0]
        fields[f"price_support_{secs}"]=np.isfinite(path).mean(axis=1)
        for f in ["flow_5","book_imb","book_add","book_remove"]:
            pressure=data[:,:,col(f)].copy()
            if shift:
                # Keep observed terminal state, scramble alignment only for the earlier interval.
                pressure[:,:-1]=np.roll(pressure[:,:-1],11 if secs==30 else 29,axis=1)
            ff=f"{f}_{secs}"
            fields["flow_avg_"+ff]=mean(pressure)
            fields["flow_support_"+ff]=np.isfinite(pressure).mean(axis=1)
            fields["flow_end_"+ff]=pressure[:,-1]
            fields["flow_intensity_"+ff]=mean(np.abs(pressure))
            for lag in [1,3,6]:
                h=pressure[:,:-lag]
                p=path[:,lag:]-path[:,:-lag]
                valid=np.isfinite(h)&np.isfinite(p)
                for sign,label in [(1,"toward"),(-1,"against")]:
                    qualifying=valid&(sign*h>=.25)
                    n=qualifying.sum(axis=1)
                    delta=sign*p
                    effects=np.where(qualifying,delta,0.)
                    # 3 pseudo-observations at zero damp tiny within-window counts; count retained as support.
                    fields[f"response_{label}_{ff}_{lag}"]=effects.sum(axis=1)/(n+3)
                    fields[f"stalled_{label}_{ff}_{lag}"]=(qualifying&(delta<=.015)).sum(axis=1)/(n+3)
                    fields[f"episodes_{label}_{ff}_{lag}"]=n/max(1,secs-lag)
    return pd.DataFrame(fields)


def make_design(frame,fit,block):
    if block=="geometry":
        cols=[c for c in frame if c.startswith("static_")]
    elif block=="marginals":
        cols=[c for c in frame if c.startswith(("static_","price_","flow_","episodes_"))]
    elif block=="response":
        cols=list(frame)
    else:
        raise ValueError(block)
    x=frame[cols].to_numpy(dtype=np.float32)
    train=x[fit]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        mu=np.nanmedian(train,axis=0)
        q=np.nanquantile(train,[.25,.75],axis=0)
    mu=np.nan_to_num(mu)
    sd=np.maximum(np.nan_to_num(q[1]-q[0]),.05)
    z=(x-mu)/sd
    missing=~np.isfinite(z)
    z=np.where(missing,0,z).clip(-5,5)
    # Piecewise-linear response, learned with ridge penalty; knots and scales come from fit prefix only.
    z=np.column_stack([np.ones(len(x)),z,np.maximum(z-.75,0),np.maximum(-z-.75,0),missing])
    return z,cols


def run(root):
    out=root/"development_response"
    out.mkdir(exist_ok=True)
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    meta,seq=M.read_x(dates,root)
    raw=M.read_raw(meta)
    y,known=M.targets(raw,meta.risk.to_numpy())
    ti=ORDERS.index("tight")
    # USD target is conditional incremental net, second target is risk-normalized comparison.
    d=(raw[:,ti,0]-raw[:,0,0]).astype(float)
    risk=meta.risk.to_numpy()
    targets=np.column_stack([d,d/risk,y[:,ti,1],y[:,ti,2],y[:,ti,3]])
    cases=[]
    daily=[]
    oof=[]
    counts=[]
    with threadpool_limits(1):
        for shift in [False,True]:
            f=features(meta,seq,shift)
            for block in (["geometry","marginals","response"] if not shift else ["response"]):
                for fold,(lo,hi) in T.FOLDS.items():
                    fit,inner,val=T.split_indices(meta,known,lo,hi,1)
                    z,cols=make_design(f,fit,block)
                    weights=T.session_weights(meta.iloc[fit].date.to_numpy())
                    iw=T.session_weights(meta.iloc[inner].date.to_numpy())
                    train=z[fit]*np.sqrt(weights[:,None])
                    tar=targets[fit]*np.sqrt(weights[:,None])
                    gram=train.T@train
                    rhs=train.T@tar
                    best=None
                    for reg in [.002,.02,.2,2.]:
                        penalty=np.diag(np.full(len(gram),reg*len(fit)))
                        penalty[0,0]=1e-8
                        beta=solve(gram+penalty,rhs,assume_a="pos")
                        inner_pred=z[inner]@beta
                        loss=np.average((inner_pred[:,0]-d[inner])**2,weights=iw)
                        if best is None or loss<best[0]:
                            best=(loss,reg,beta)
                    pred=z[val]@best[2]
                    for mode in ["net","guard"]:
                        score=pred[:,0].copy()
                        if mode=="guard":
                            score-=.25*np.maximum(0,pred[:,2])*risk[val]+.15*risk[val]*pred[:,4].clip(0,1)
                        choose=np.round(score,8)>.03
                        delta=np.where(choose,d[val],0.)
                        v=meta.iloc[val][KEY+["gate_ns"]].reset_index(drop=True)
                        v["tight"]=choose
                        v["delta"]=delta
                        v["score"]=score
                        v["known"]=known[val]
                        v["block"]=block
                        v["shifted"]=shift
                        v["mode"]=mode
                        v["fold"]=fold
                        oof.append(v)
                        grp=v[v.known].groupby("date").agg(delta=("delta","mean"),coverage=("tight","mean"),pairs=("delta","size")).reset_index()
                        grp["fold"]=fold
                        grp["block"]=block
                        grp["shifted"]=shift
                        grp["mode"]=mode
                        daily.append(grp)
                        cases.append(dict(block=block,shifted=shift,mode=mode,fold=fold,n=len(val),unknown=int((~known[val]).sum()),effective_sessions=len(grp),
                            fit_n=len(fit),inner_n=len(inner),learned_columns=len(best[2]),measured_features=len(cols),ridge_lambda=best[1],
                            day_equal=grp.delta.mean(),coverage=grp.coverage.mean(),known_total=np.nansum(delta[known[val]])))
    pd.DataFrame(cases).to_csv(out/"summary.csv",index=False)
    pd.concat(oof,ignore_index=True).to_parquet(out/"oof.parquet",index=False)
    g=pd.concat(daily,ignore_index=True)
    g.to_csv(out/"daily.csv",index=False)
    comparisons=[]
    rng=np.random.default_rng(331)
    for mode in ["net","guard"]:
        tmp=g[g["mode"].eq(mode)].copy()
        tmp["arm"]=tmp.block+np.where(tmp.shifted,"_shift","")
        wide=tmp.pivot(index="date",columns="arm",values="delta")
        for other in ["geometry","marginals","response_shift"]:
            ds=(wide.response-wide[other]).to_numpy()
            boots=ds[rng.integers(0,len(ds),(4000,len(ds)))].mean(1)
            comparisons.append(dict(mode=mode,reference=other,paired_sessions=len(ds),mean=ds.mean(),
                ci025=np.quantile(boots,.025),ci975=np.quantile(boots,.975),positive_days=(ds>0).sum()))
    pd.DataFrame(comparisons).to_csv(out/"paired_response_increment.csv",index=False)
    save_json(out/"receipt.json",dict(status="COMPLETE",dates=dates,independent_evaluation_ends=max(dates),
        primary_measure="mean per session of paired USD/oz gain over hard; probes excluded from final model competition",
        lag_seconds=[1,3,6],windows=[30,90],threshold=.25,shrinkage_pseudo_count=3))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    run(p.parse_args().root)
