"""Weekly learning attribution and strictly prequential configuration choice."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"data"


def metrics(actual, predicted):
    valid=np.isfinite(actual)&np.isfinite(predicted)
    y=actual[valid]
    p=np.clip(predicted[valid],1e-7,1-1e-7)
    if not len(p):return dict(n=0,ll=np.nan,auc=np.nan,brier=np.nan,rate=np.nan)
    return dict(n=len(p),ll=float((-(y*np.log(p)+(1-y)*np.log1p(-p))).mean()),
                auc=float(roc_auc_score(y,p)) if np.unique(y).size==2 else np.nan,
                brier=float(np.mean((p-y)**2)),rate=float(y.mean()))


def add_truth(meta):
    with np.load(DATA/"arrays.npz") as f:
        for i,h in enumerate([5,15,30]):
            meta["true_reach"+str(h)]=f["y_reach"][:,i]
            meta["true_dir"+str(h)]=f["y_dir"][:,i]
        meta["true_break"]=f["y_break"]
        meta["external_break"]=f["p_break"]
    return meta


def compute_metrics(data):
    rows=[]
    for (variant,fold),g in data.groupby(["variant","fold_id"],sort=True):
        row=dict(variant=variant,fold_id=fold,n_slots=len(g))
        for out,y,key in [("p_break","true_break","break"),("external_break","true_break","extbreak"),
                          ("p_reach","true_reach15","reach"),("p_follow","true_dir15","dir"),
                          ("p_follow5","true_dir5","dir5"),("p_follow30","true_dir30","dir30")]:
            m=metrics(g[y].to_numpy(),g[out].to_numpy())
            row.update({key+"_"+k:v for k,v in m.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def block_intervals(deltas):
    values=np.asarray(deltas,dtype=float)
    values=values[np.isfinite(values)]
    if not len(values): return [np.nan,np.nan]
    rng=np.random.default_rng(984)
    n=len(values);width=min(4,n)
    starts=rng.integers(0,n,size=(5000,int(np.ceil(n/width))))
    indices=(starts[...,None]+np.arange(width))%n
    attempts=values[indices.reshape(len(starts),-1)[:,:n]].mean(1)
    return np.quantile(attempts,[.025,.975])


def adaptive(data,weeks):
    from train import CONFIGS
    names=sorted(set(data.variant.unique()).intersection({"mamba_"+name for name in CONFIGS}))
    init={}
    for name in names:
        foldval=pd.read_csv(HERE/"runs"/name.removeprefix("mamba_")/"inner_october.csv")
        init[name]=float(foldval.iloc[-1].inner_dir_ll)
    ledger=[]
    picks=[]
    for fold in sorted(weeks.fold_id.unique()):
        history=weeks[weeks.fold_id.between(max(0,fold-4),fold-1)]
        means=history.groupby("variant").dir_ll.mean().dropna().to_dict() if fold else init
        best=min((n for n in names if n in means),key=lambda n:(means[n],n))
        rows=data[data.fold_id.eq(fold)&data.variant.eq(best)].copy()
        assert not rows.empty
        rows["chosen_candidate"]=best
        rows["variant"]="mamba_adaptive"
        ledger.append(rows)
        picks.append(dict(fold_id=fold,choice=best,prior_ll=means[best],prior_folds=sorted(history.fold_id.unique().tolist())))
    pd.DataFrame(picks).to_csv(HERE/"adaptive_choices.csv",index=False)
    result=pd.concat(ledger,ignore_index=True)
    # This selector optimizes direction. A direction-only generation has no trained
    # monetary heads; in that case do not fabricate a continuous weekly cash policy.
    if result[["ev_follow","ev_invert"]].isna().any().any():
        result[["ev_follow","ev_invert"]]=np.nan
    return result


def main():
    from train import CONFIGS,REPRESENTATIONS,merge
    required=set(CONFIGS)|set(REPRESENTATIONS)|{"nested_epochs"}
    missing=sorted(n for n in required if not (HERE/"runs"/n/"predictions.parquet").is_file())
    if missing:raise RuntimeError("Pending predeclared Mamba evaluations: "+str(missing))
    if not all((HERE/"runs"/n/"rank_thresholds.csv").is_file() for n in ["core","no_break"]):
        raise RuntimeError("Pending past-only cash rank calibration")
    merge()
    pred=pd.read_parquet(HERE/"predictions.parquet")
    pred=pred[pred.variant.ne("mamba_adaptive")]
    race_mask=pred.variant.isin(["mamba_race","mamba_race_structural"])
    if race_mask.any():
        r=pred.loc[race_mask]
        fave=r.race_follow_first+r.race_tie_follow
        opp=r.race_opp_first+r.race_tie_opp
        flat=r.race_flip_first+r.race_none
        pred.loc[race_mask,"action_race_rule"]=np.where(flat>=np.maximum(fave,opp),0,np.where(fave>=opp,1,-1))
    if "mamba_race" in set(pred.variant) and "mamba_race_structural" not in set(pred.variant):
        g=pred[pred.variant.eq("mamba_race")]
        pred=pd.concat([pred,g.assign(variant="mamba_race_structural",p_follow=g.race_follow,p_reach=g.race_reach)],ignore_index=True)
    base_fields=pred.columns.tolist()
    meta=add_truth(pd.read_parquet(DATA/"meta.parquet"))
    keep=["origin_id","available_history_minutes","family","scale","session_bucket","side","exit_ns",
          "maturity_15_ns","external_break",*[c for c in meta if c.startswith("true_")]]
    full=pred.merge(meta[keep],on="origin_id",validate="many_to_one")
    weeks=compute_metrics(full)
    chosen=adaptive(full,weeks)
    combined=pd.concat([pred,chosen[base_fields]],ignore_index=True)
    assert not combined.duplicated(["variant","origin_id"]).any()
    temp=HERE/"with_adaptive.tmp.parquet"
    combined.to_parquet(temp,index=False)
    temp.replace(HERE/"predictions.parquet")
    all_rows=pd.concat([full,chosen],ignore_index=True)
    weeks=pd.concat([weeks,compute_metrics(chosen)],ignore_index=True)
    weeks.to_csv(HERE/"weekly.csv",index=False)
    rows=[];effects=[]
    ref=weeks[weeks.variant.eq("mamba_core")].set_index("fold_id")
    for name,g in all_rows.groupby("variant"):
        local=weeks[weeks.variant.eq(name)].set_index("fold_id")
        row=dict(variant=name,dir_weeks_better_uniform=int(local.dir_ll.lt(np.log(2)).sum()),
                 dir_median_week_ll=local.dir_ll.median(),
                 dir_mean_week_ll_without_partial=local.loc[local.index<local.index.max(),"dir_ll"].mean())
        for key,actual,output in [("dir","true_dir15","p_follow"),("reach","true_reach15","p_reach"),
                                  ("break","true_break","p_break")]:
            m=metrics(g[actual].to_numpy(),g[output].to_numpy())
            for k,v in m.items():row[key+"_pooled_"+k]=v
            for metric in ["ll","auc","brier"]:
                row[key+"_weekly_"+metric]=local[key+"_"+metric].mean()
        rows.append(row)
        diff=local.dir_ll-ref.dir_ll
        low,high=block_intervals(diff)
        effects.append(dict(variant=name,delta_weekly_ll_vs_core=diff.mean(),
                            lo=low,hi=high,better_weeks=int(diff.lt(0).sum()),weeks=int(diff.count())))
    pd.DataFrame(rows).to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(effects).to_csv(HERE/"paired.csv",index=False)
    contrasts=[]
    for left,right in [("matched_lstm","core"),("matched_lstm_seed2","core_seed2"),
           ("decay_cycle","mean_cycle_lr"),("decay_cycle","core"),("ssl","core"),
           ("bricks","core"),("hybrid","core"),("core","no_break"),("core_seed2","no_break_seed2"),
           ("mixture","mixture_internal"),("nested_epochs","core"),("batch256","core"),
           ("batch256_double","core"),("batch256_double","batch256"),("race","core"),
           ("race_structural","race"),("race_structural","core"),("flat_break_source","core"),
           ("flat_break_source","no_break")]:
        a=weeks[weeks.variant.eq("mamba_"+left)].set_index("fold_id")
        b=weeks[weeks.variant.eq("mamba_"+right)].set_index("fold_id")
        if a.empty or b.empty:continue
        r=dict(left=left,right=right)
        for key in ["dir_ll","dir_auc","reach_ll","break_ll"]:
            d=(a[key]-b[key]).dropna()
            l,h=block_intervals(d)
            r.update({key+"_delta":d.mean(),key+"_lo":l,key+"_hi":h,key+"_n":len(d),
                      key+"_below_zero":d.lt(0).sum()})
        contrasts.append(r)
    pd.DataFrame(contrasts).to_csv(HERE/"explicit_pairs.csv",index=False)
    core=all_rows[all_rows.variant.eq("mamba_core")].copy()
    core["coverage_group"]=pd.cut(core.available_history_minutes,[0,30,54,59,60],include_lowest=True)
    core["mechanic"]=core.scale.astype(str)+"/"+core.family
    strata=[]
    for col in ["coverage_group","family","scale","session_bucket","side","mechanic"]:
        for label,g in core.groupby(col,observed=True):
            a=metrics(g.true_dir15.to_numpy(),g.p_follow.to_numpy())
            strata.append(dict(group=col,value=str(label),**a))
    pd.DataFrame(strata).to_csv(HERE/"segments.csv",index=False)
    # Strictly descriptive strata on the identical OOF rows. The upcoming hit belongs to
    # the future and partitions evaluation only. Conditioning on it is never an admission.
    core["pband"]=pd.cut(core.external_break,[-.001,.5,.8,.95,1.001],include_lowest=True)
    core["hit_timing"]=np.select([core.true_dir15.notna() & core.exit_ns.gt(0)&core.maturity_15_ns.le(core.exit_ns),
         core.true_dir15.notna()&core.exit_ns.gt(0)&core.maturity_15_ns.gt(core.exit_ns)],
         ["before_exit","after_exit"],default="unresolved")
    risk_detail=[]
    for left,right in [("core","no_break"),("core_seed2","no_break_seed2"),("mixture","mixture_internal"),
                       ("hybrid","hybrid_no_break"),("bricks","bricks_no_break")]:
        a=pred[pred.variant.eq("mamba_"+left)][["origin_id","p_follow"]]
        b=pred[pred.variant.eq("mamba_"+right)][["origin_id","p_follow"]]
        if a.empty or b.empty:continue
        detail=core[["origin_id","true_dir15","mechanic","pband","hit_timing","fold_id"]].merge(
            a,on="origin_id",validate="one_to_one").merge(b,on="origin_id",suffixes=("_with","_off"),validate="one_to_one")
        detail["epochs"]=pd.cut(detail.fold_id,[-1,9,19,29,43],labels=["0–9","10–19","20–29","30–43"])
        for col in ["pband","hit_timing","mechanic","epochs"]:
            for level,g in detail.groupby(col,observed=True):
                with_score=metrics(g.true_dir15.to_numpy(),g.p_follow_with.to_numpy())
                off_score=metrics(g.true_dir15.to_numpy(),g.p_follow_off.to_numpy())
                risk_detail.append(dict(pair=left+" vs "+right,lens=col,level=str(level),n=with_score["n"],
                        auc_with=with_score["auc"],auc_without=off_score["auc"],
                        delta_ll=with_score["ll"]-off_score["ll"],
                        n_action_flip=int(((g.p_follow_with>=.5)!=(g.p_follow_off>=.5)).sum())))
    pd.DataFrame(risk_detail).to_csv(HERE/"break_feature_pairs.csv",index=False)
    print(pd.DataFrame(rows)[["variant","dir_pooled_auc","dir_weekly_auc","dir_weekly_ll","reach_pooled_auc","break_pooled_auc"]].to_string(index=False))


if __name__=="__main__":main()
