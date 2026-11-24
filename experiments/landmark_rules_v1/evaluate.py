"""Chronological research comparison of context-conditioned rules on matched GC clock slots."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score

CAL = "2026-08-26"
TEST = ("2026-08-27","2026-08-28")
OUT = Path("research_results/landmark_rules_v1")


def matrix(frame, cols, train):
    x = frame[cols].to_numpy(dtype=float,copy=True)
    x[~np.isfinite(x)] = np.nan
    med = pd.DataFrame(x[train]).median().fillna(0).to_numpy()
    return np.where(np.isnan(x), med, x).astype("float32"), med


def fit_forests(frame, features, train, target, activity):
    x, med = matrix(frame, features, train)
    eligible = frame.eligible.to_numpy(dtype=bool)
    use = train & eligible & np.isfinite(target).all(axis=1)
    use_activity = train & eligible & np.isfinite(activity)
    if use.sum()<10 or use_activity.sum()<10:
        raise ValueError("Fewer than ten fully observed training anchors")
    def make(mask, seed):
        return ExtraTreesRegressor(n_estimators=16, max_depth=5, min_samples_leaf=max(6,int(mask.sum()/30)),
                                   max_features=1., random_state=seed,n_jobs=2)
    economics = make(use, 181).fit(x[use],target[use])
    shape = make(use_activity, 229).fit(x[use_activity],activity[use_activity])
    return (economics.predict(x).reshape(len(x),target.shape[1]),shape.predict(x),
            dict(features=features,impute=med,economics=economics,shape=shape,n_fit=int(use.sum()),
                 n_fit_activity=int(use_activity.sum())))


def run(slots,outcomes,groups,out):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    s=slots.sort_values("anchor_ns").reset_index(drop=True).copy()
    if s.anchor_ns.duplicated().any() or outcomes.duplicated(["anchor_ns","rule"]).any():
        raise ValueError("Duplicate slot or treatment")
    s["date"]=s.date.astype(str)
    if "pair" not in s:
        s["pair"]=s.b_id.astype(str)+"/"+s.c_id.astype(str)
    days=s.date.to_numpy()
    train=days<CAL
    cal=days==CAL
    study=np.isin(days,TEST)
    eligible=s.eligible.to_numpy(dtype=bool)
    names=sorted(set(outcomes.rule)-{"WAIT"})
    if not names:
        raise ValueError("No trading rules supplied")
    if np.any(~(train|cal|study)):
        raise ValueError("Unexpected dates, explicit protocol revision required")
    rule_names=np.asarray(["WAIT",*names])
    def pivot(k):
        return outcomes.pivot(index="anchor_ns",columns="rule",values=k).reindex(index=s.anchor_ns,columns=rule_names).to_numpy(float)
    y=pivot("net")
    gross=pivot("gross")
    count=pivot("n")
    censored=pivot("unknown")
    if not np.all(y[:,0]==0) or not np.isfinite(censored).all():
        raise ValueError("Incomplete menu table or invalid WAIT")
    known=(censored==0)&np.isfinite(y)
    y=np.where(known,y,np.nan)
    y_active=y[:,1:]
    train_known=train & eligible & np.isfinite(y_active).all(axis=1)
    mean=y_active[train_known].mean(0)
    fixed_idx=int(mean.argmax()+1)
    all_rows=np.arange(len(s))
    # Shrink rare reference pairs back toward the market-wide training rule means.
    pair=s.pair.astype(str).to_numpy()
    pair_pred=np.broadcast_to(mean,(len(s),len(mean))).copy()
    pair_prior={}
    for label in np.unique(pair[train_known]):
        use=train_known&(pair==label)
        mu=(y_active[use].sum(0)+12*mean)/(use.sum()+12)
        pair_pred[pair==label]=mu
        pair_prior[label]=mu
    values={"fixed":np.tile(mean,(len(s),1)),"pair":pair_pred}
    models={}
    act=s.activity.to_numpy(float)
    shape_rows=[]
    preds=[]
    scores={}
    for variant,families in [("geometry",["geometry"]),("rich",["geometry","vwap","flow","fft"]),
                             ("sequence",["geometry","vwap","flow","fft","sequence"])]:
        cols=list(dict.fromkeys(c for key in families for c in groups[key]))
        pred,pa,model=fit_forests(s,cols,train,y_active,act)
        models[variant]=model
        values[variant]=pred
        scores[variant]=pa
        for label,period in [(CAL,cal),*( (d,days==d) for d in TEST),("test",study)]:
            keep=eligible&period&np.isfinite(act)
            actual=act[keep]
            threshold=np.quantile(pa[train&eligible],.65)
            high=keep&(pa>=threshold)
            shape_rows.append(dict(model=variant,period=label,n=int(keep.sum()),n_high=int(high.sum()),
                rate=actual.mean() if keep.any() else np.nan,high_rate=act[high].mean() if high.any() else np.nan,
                auc=roc_auc_score(actual,pa[keep]) if len(np.unique(actual))>1 else np.nan,
                brier=brier_score_loss(actual,pa[keep].clip(0,1)) if keep.any() else np.nan))
    gate_floor=float(np.quantile(scores["sequence"][train&eligible],.65))
    gate=scores["sequence"]>=gate_floor
    picks={"WAIT":np.zeros(len(s),dtype=int)}
    for name,pred in values.items():
        forced=pred.argmax(axis=1)+1
        best=pred[all_rows,forced-1]
        picks[name+"_all"]=np.where(eligible,forced,0)
        picks[name+"_positive"]=np.where(eligible&(best>0),forced,0)
        # Common gate isolates which actual trading rule is chosen, including a fixed-rule ablation.
        picks[name+"_common_activity"]=np.where(eligible&gate,forced,0)
    # Only calibration can select the economically admitted policy. Ties prefer WAIT.
    cands=["WAIT","fixed_positive","pair_positive","geometry_positive","rich_positive","sequence_positive",
           "fixed_common_activity","sequence_common_activity"]
    common_cal=cal & np.logical_and.reduce([known[all_rows,picks[k]] for k in cands])
    def cal_score(role):
        realized=y[all_rows,picks[role]][common_cal]
        return realized.sum() if np.isfinite(realized).all() else -np.inf
    winner=max(cands,key=cal_score)
    picks["admitted"]=picks[winner].copy()
    ckpt=dict(models=models,names=names,mean=mean,pair_prior=pair_prior,gate_floor=gate_floor,
              fixed_name=names[fixed_idx-1],admitted=winner,cal_known=int(common_cal.sum()),cal_slots=int(cal.sum()),calibration={k:float(cal_score(k)) for k in cands})
    joblib.dump(ckpt,out/"rule_models.joblib",compress=2)
    for name,idx in picks.items():
        preds.append(pd.DataFrame(dict(anchor_ns=s.anchor_ns,date=days,eligible=eligible,pair=pair,
            policy=name,rule=rule_names[idx],net=y[all_rows,idx],gross=np.where(known[all_rows,idx],gross[all_rows,idx],np.nan),
            n=count[all_rows,idx],known=known[all_rows,idx],activity_score=scores["sequence"],activity_gate=gate)))
    book=pd.concat(preds,ignore_index=True)
    book.to_parquet(out/"policy_book.parquet",index=False)
    metrics=[]
    for label,period in [(CAL,cal),*((d,days==d) for d in TEST),("test",study)]:
        for name,idx in picks.items():
            ids=all_rows[period]
            kn=known[ids,idx[period]]
            n=count[ids,idx[period]]
            g=gross[ids,idx[period]]
            sel=idx[period]
            cash=y[ids,sel]
            metrics.append(dict(period=label,policy=name,slots=len(ids),eligible=int(eligible[ids].sum()),
                rules_selected=int((sel>0).sum()),traded_slots=int((n>0).sum()),n_known_legs=int(n[kn].sum()),
                unknown=int((~kn).sum()),known_net=np.nansum(cash),fee005=np.sum((g-.05*n)[kn]),fee060=np.sum((g-.6*n)[kn])))
    pairs=[]
    for d,period in [*((d,days==d) for d in TEST),("test",study)]:
        for name,choice in picks.items():
            for control in ("WAIT","fixed_all","fixed_common_activity"):
                reference=picks[control]
                ok=period&known[all_rows,choice]&known[all_rows,reference]
                a=y[all_rows,choice][ok]
                b=y[all_rows,reference][ok]
                pairs.append(dict(period=d,policy=name,reference=control,paired_known=int(ok.sum()),
                    missing=int(period.sum()-ok.sum()),delta=(a-b).sum(),
                    changed_actions=int((choice[ok]!=reference[ok]).sum()),changed_cash=int((np.abs(a-b)>1e-6).sum())))
    pd.DataFrame(pairs).to_csv(out/"paired_rule_results.csv",index=False)
    pd.DataFrame(metrics).to_csv(out/"policy_metrics.csv",index=False)
    pd.DataFrame(shape_rows).to_csv(out/"activity_metrics.csv",index=False)
    freq=book[book.date.isin(TEST)].groupby(["policy","pair","rule"]).agg(
        slots=("anchor_ns","size"),known=("known","sum"),net=("net","sum"),n=("n","sum"))
    freq.to_csv(out/"choices_by_pair.csv")
    # Diagnostic hindsight budget only over full menus with every arm known.
    rows=[]
    for d in [*TEST,"test"]:
        j=study if d=="test" else days==d
        use=j&eligible&known.all(1)
        v=y[use]
        rows.append(dict(period=d,eligible=int((j&eligible).sum()),known_menus=int(use.sum()),
            positive_menus=int((v.max(1)>0).sum()),oracle_sum=v.max(1).sum()))
    pd.DataFrame(rows).to_csv(out/"rule_opportunities.csv",index=False)
    regime=pd.DataFrame(dict(anchor_ns=s.anchor_ns,pair=pair,eligible=eligible,phase=np.where(train,"train",np.where(cal,"cal","test"))))
    merged=outcomes.merge(regime,on="anchor_ns",validate="m:1",suffixes=("","_anchor"))
    for col in ("pair","eligible"):
        if col+"_anchor" in merged:merged[col]=merged[col+"_anchor"]
    paid=merged[merged.eligible].copy()
    paid["cash"]=paid.net.where(paid.unknown.eq(0))
    paid.groupby(["phase","pair","rule"]).agg(slots=("anchor_ns","size"),known=("cash","count"),
           mean_known_cash=("cash","mean"),net=("cash","sum"),legs=("n","sum")).to_csv(out/"rule_payoffs_by_pair.csv")
    return winner


if __name__=="__main__":
    from .context import GROUPS
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=OUT)
    root=ap.parse_args().root
    selected=run(pd.read_parquet(root/"anchors.parquet"),pd.read_parquet(root/"outcomes.parquet"),GROUPS,root)
    print("Calibration-selected policy:",selected)

