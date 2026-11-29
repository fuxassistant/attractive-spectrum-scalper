"""Trace the latent physical stage between +0.25R and a TIGHT stop taking effect.

Acceptance, timing and terminal path are future labels. Inputs are immutable observations available at the gate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from . import kernel
from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_response as R
from . import profit_sequence_feasibility as E
from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,NS,save_json
from experiments.amplitude_oracle_v1 import episodes
from experiments.amplitude_oracle_v1.run import sha256


def build(root,limit=None):
    out=root/"development_activation"
    (out/"days").mkdir(parents=True,exist_ok=True)
    cfg=json.loads((SOURCE/"protocol.json").read_text())
    dates=[d for d in cfg["dates"] if d<"2026-03-01"]
    plans=np.asarray([[0,0,*p[1:]] for p in cfg["config"]["treatments"] if p[0] in ("hard","tight")],dtype=float)
    for date in dates[:limit]:
        dest=out/"days"/(date+".parquet")
        if dest.exists():continue
        fields=KEY+["gate_ns","fill_offset","entry_price","stop_px","target_px","risk","net_hard","net_tight","hold_hard","hold_tight"]
        source=pd.read_parquet(SOURCE/"days"/(date+".parquet"),columns=fields)
        m=source[source.gate_ns.ge(0)].sort_values(KEY).reset_index(drop=True)
        day=episodes.load_native(date)
        for px in [day.bid,day.ask]:
            valid=px[day.segment>=0]
            if np.max(np.abs(valid-np.rint(valid/.1)*.1),initial=0)>1e-7:
                raise AssertionError("Native price outside the fixed tick lattice")
        ends=np.r_[np.flatnonzero(day.segment[1:]!=day.segment[:-1])+1,len(day.segment)]
        q=[]
        for r in m.itertuples(index=False):
            origin=int(r.origin_ns)
            ix=day.t_ns.searchsorted(origin,"right")-1
            end=min(ends[ends.searchsorted(ix,"right")],day.t_ns.searchsorted(origin+667*NS,"right"))
            raw=kernel.run_exits(day.t_ns[ix:end],day.bid[ix:end],day.ask[ix:end],origin,int(r.fill_offset),
                int(r.side),r.entry_price,r.target_px,r.stop_px,540,r.risk,plans,100,.30,5)
            np.testing.assert_allclose(raw[:,3],[r.net_hard,r.net_tight],atol=1e-7,rtol=0,equal_nan=True)
            np.testing.assert_allclose(raw[:,2],[r.hold_hard,r.hold_tight],atol=1e-7,rtol=0,equal_nan=True)
            h,t=raw
            terminal=(t[0]==1 and h[0]==1)
            dt=(origin+int(t[13])-int(r.gate_ns))/NS if t[12]==1 else np.nan
            if np.isfinite(dt) and dt<-1e-9:
                raise AssertionError("Physical intervention preceded gate")
            if terminal:
                delta=t[3]-h[3]
                if t[12]==0 and (abs(delta)>1e-6 or abs(t[2]-h[2])>1e-6):
                    raise AssertionError("Controller changed before first accepted amendment")
                marked=t[5]-.30>=.50*r.risk-1e-8
                state=("threshold_not_marked" if not marked else "threshold_marked_without_amendment") if t[12]==0 else (
                    "active_same_exit" if abs(delta)<1e-6 and abs(t[2]-h[2])<1e-6 else
                    "active_same_net_different_time" if abs(delta)<1e-6 else "active_improved" if delta>0 else "active_harmed")
            else:
                state="incomplete_pair"
                delta=np.nan
                marked=np.nan
            q.append(dict(active=t[12],gate_to_first_accept_s=dt,stop_updates=t[15],tight_mfe=t[5],
                marked_activation_threshold=marked,phase=state,complete_pair=terminal,delta=delta,
                hard_hold_s=h[2],tight_hold_s=t[2],hard_reason=int(h[11]),tight_reason=int(t[11]),
                active_to_exit_s=(t[10]-t[13])/NS if t[12]==1 else np.nan))
        result=pd.concat([m[KEY+["gate_ns","risk"]],pd.DataFrame(q)],axis=1)
        temp=dest.with_suffix(".partial")
        result.to_parquet(temp,index=False)
        temp.replace(dest)
    if limit is not None and limit<len(dates):
        return
    save_json(out/"labels_complete.json",dict(dates=dates,source_sha=sha256(Path(__file__)),kernel_sha=sha256(Path(kernel.__file__)),
        columns="Exact shared native fill, both terminal net/hold reproduced; activation time is the first accepted modification, not a threshold crossing.",
        hashes={d:sha256(out/"days"/(d+".parquet")) for d in dates}))


def constant_prob(y,w):
    return float(np.average(y,weights=w))


def classifier(x,y,w,test,seed):
    if not np.unique(y).size==2:
        return np.full(len(test),float(y[0]))
    model=HistGradientBoostingClassifier(max_depth=3,max_iter=75,learning_rate=.055,l2_regularization=2,min_samples_leaf=60,
        early_stopping=False,random_state=seed)
    return model.fit(x,y,sample_weight=w).predict_proba(test)[:,1]


def regressor(x,y,w,test,seed):
    model=HistGradientBoostingRegressor(max_depth=3,max_iter=75,learning_rate=.055,l2_regularization=2,min_samples_leaf=60,
        early_stopping=False,random_state=seed)
    return model.fit(x,y,sample_weight=w).predict(test)


def fit(root):
    out=root/"development_activation"
    dates=json.loads((out/"labels_complete.json").read_text())["dates"]
    m,seq=M.read_x(dates,root)
    labels=pd.concat([pd.read_parquet(out/"days"/(d+".parquet")) for d in dates],ignore_index=True)
    if not labels[KEY+["gate_ns"]].equals(m[KEY+["gate_ns"]]):
        raise AssertionError("Inconsistent label keys")
    labels["month"]=labels.date.str[:7]
    phase=labels.groupby(["month","phase"],dropna=False).agg(n=("date","size"),sessions=("date","nunique"),mean_delta=("delta","mean"),
        mean_hard_hold=("hard_hold_s","mean"),mean_tight_hold=("tight_hold_s","mean"),median_to_activation=("gate_to_first_accept_s","median"),
        median_activation_to_exit=("active_to_exit_s","median")).reset_index()
    phase.to_csv(out/"physical_stages.csv",index=False)
    raw=M.read_raw(m)
    y,known=M.targets(raw,m.risk.to_numpy())
    x=R.features(m,seq,False)
    x=x[[c for c in x if c.startswith(("static_","price_","flow_avg_","flow_intensity_","flow_end_","response_"))]].to_numpy(np.float32)
    active=labels.active.to_numpy()==1
    geom=E.inputs(m)
    possible=E.masks(geom)[0][:,ORDERS.index("tight")]
    if (active&~possible).any():
        raise AssertionError("A statically impossible amendment was accepted")
    delta=labels.delta.to_numpy(float)
    bytime=labels.gate_to_first_accept_s.to_numpy(float)
    stats=[]
    value=[]
    decisions=[]
    with threadpool_limits(1):
      for fold,(lo,hi) in T.FOLDS.items():
        fit,inner,val=T.split_indices(m,known,lo,hi,1)
        # No hyperparameter tuning; include the inner past dates so both estimators receive identical history.
        train=np.union1d(fit,inner)
        w=T.session_weights(m.iloc[train].date.to_numpy())
        valid=known[val]
        ix=np.r_[val,train]
        p=classifier(x[train],active[train],w,x[ix],19)
        pa=p[:len(val)]
        direct=regressor(x[train],delta[train],w,x[val],19)
        was=active[train]
        cond=regressor(x[train][was],delta[train][was],w[was],x[val],19)
        effective=active[train]&(np.abs(delta[train])>1e-6)
        p_help=classifier(x[train][effective],delta[train][effective]>0,w[effective],x[val],19)
        pred={"accepted":pa,"help_if_cash_changed":p_help}
        true={"accepted":active,"help_if_cash_changed":delta>0}
        for limit in [2,10,30,60]:
            key="accepted_by_"+str(limit)+"s"
            tar=active&(bytime<=limit)
            true[key]=tar
            pred[key]=classifier(x[train],tar[train],w,x[val],19)
        for key,prob in pred.items():
            use=valid.copy()
            past=np.ones(len(train),bool)
            if key=="help_if_cash_changed":
                use&=np.abs(delta[val])>1e-6
                past=effective
            truth=true[key][val[use]].astype(int)
            prior=constant_prob(true[key][train[past]],w[past])
            stats.append(dict(fold=fold,target=key,forecaster="boosted_state",known=int(use.sum()),sessions=m.iloc[val[use]].date.nunique(),event_rate=truth.mean(),
                population="all",predicted_mean=prob[use].mean(),auc=roc_auc_score(truth,prob[use]),brier=np.mean((truth-prob[use])**2),prior_brier=np.mean((truth-prior)**2)))
            inside=use&possible[val]
            residual=true[key][val[inside]].astype(int)
            if residual.size and np.unique(residual).size==2:
                allowed_past=past&possible[train]
                fixed=constant_prob(true[key][train[allowed_past]],w[allowed_past])
                stats.append(dict(fold=fold,target=key,forecaster="boosted_state",known=int(inside.sum()),sessions=m.iloc[val[inside]].date.nunique(),
                    population="structurally_possible",event_rate=residual.mean(),predicted_mean=prob[inside].mean(),
                    auc=roc_auc_score(residual,prob[inside]),brier=np.mean((residual-prob[inside])**2),prior_brier=np.mean((residual-fixed)**2)))
                if key!="help_if_cash_changed":
                    mechanical=np.where(possible[val[use]],fixed,0.)
                    stats.append(dict(fold=fold,target=key,forecaster="mechanical_support_then_constant",known=int(use.sum()),
                        sessions=m.iloc[val[use]].date.nunique(),population="all",event_rate=truth.mean(),predicted_mean=mechanical.mean(),
                        auc=roc_auc_score(truth,mechanical),brier=np.mean((truth-mechanical)**2),prior_brier=np.mean((truth-prior)**2)))
        arms={"hard":np.zeros(len(val),bool),"all_tight":np.ones(len(val),bool),"direct_delta":direct>.03,
            "activation_times_conditional_delta":pa*cond>.03,"activation_top_quintile_only":pa>np.quantile(p[len(val):],.8),
            "oracle_sign_upper_bound":delta[val]>1e-6}
        result=m.iloc[val][KEY+["gate_ns"]].reset_index(drop=True)
        result["p_accepted"]=pa
        result["delta_if_accepted"]=cond
        result["direct_delta"]=direct
        for role,take in arms.items():
            result["take_"+role]=take
            ev=np.where(take[valid],delta[val[valid]],0.)
            day=pd.DataFrame({"date":m.iloc[val[valid]].date.to_numpy(),"net":ev}).groupby("date").net.mean()
            value.append(dict(fold=fold,policy=role,pairs=int(valid.sum()),sessions=len(day),switch_fraction=take.mean(),
                total_delta=ev.sum(),day_mean=day.mean(),improved=int((ev>1e-6).sum()),harmed=int((ev< -1e-6).sum())))
        decisions.append(result)
    pd.concat(decisions,ignore_index=True).to_parquet(out/"oof_choices.parquet",index=False)
    pd.DataFrame(stats).to_csv(out/"stage_forecasts.csv",index=False)
    pd.DataFrame(value).to_csv(out/"stage_policy_value.csv",index=False)
    save_json(out/"receipt.json",dict(status="COMPLETE",source_sha=sha256(Path(__file__)),rows=len(labels),
        paired_complete=int(labels.complete_pair.sum()),date_count=len(dates),last_date=max(dates),
        note="Predicting a physically accepted amendment and predicting its paired net benefit are separate tasks. Oracle sign upper bound uses future net only as a diagnostic."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("steps",nargs="+",choices=["build","fit"])
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--limit-days",type=int,help="Build a resumable prefix of the pre-March label ledger")
    a=p.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for step in a.steps:
        if step=="build":
            build(a.root,a.limit_days)
        else:
            fit(a.root)
