"""Summarize reproducible pre-March experiments at the level of outer sessions and seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from . import profit_sequence_select as S
from . import profit_sequence_train as T
from . import profit_sequence_controls as C
from . import profit_sequence_model as M
from . import profit_sequence_transfer as U
from .profit_sequence_data import DEST,KEY,ORDERS,save_json


def records(root):
    rows=[]
    for kind,sub in [("direct","cv"),("hurdle","hurdle_cv"),("binary","binary_cv")]:
        for marker in sorted((root/sub).glob("*/*/scored.json")):
            rec=json.loads(marker.read_text())
            cfg=rec["cfg"]
            if cfg["epochs"]<15:
                continue
            summary=pd.read_csv(marker.parent/"summary.csv")
            receipt=json.loads((marker.parent/"complete.json").read_text())
            for m in summary.itertuples(index=False):
                rows.append(dict(kind=kind,arch=cfg["arch"],mode=cfg["mode"],sec=cfg["seconds"],seed=cfg["seed"],subset=cfg["subset"],
                    shuffle_order=cfg.get("shuffle_order",False),shuffle_labels=cfg.get("shuffle_labels",False),
                    criterion=cfg.get("criterion","direct"),trial=cfg.get("substitute","natural"),clock=cfg.get("clock","wall"),
                    shared=cfg.get("shared",False),fold=rec["fold"],rule=m.rule,eligible=S._eligible(cfg),
                    train_n=rec.get("fit_n",rec.get("train_n")),eval_n=m.all_gate_rows,unknown=m.unknown_pairs,net_delta_sum=m.net_delta_sum,
                    day_equal=m.mean_daily_delta_per_gate,coverage=m.nonhard/m.all_gate_rows,dd_delta=m.dd_delta_mean,mae_delta=m.mae_delta_mean,
                    conditional_auc=rec.get("conditional_sign_auc"),brier=rec.get("weighted_brier"),epochs=receipt["epochs"],seconds=receipt.get("seconds"),
                    family=S.family_id(cfg,kind)))
    return pd.DataFrame(rows)


def describe(root,output):
    output.mkdir(exist_ok=True,parents=True)
    r=records(root)
    r.to_csv(output/"fold_runs.csv",index=False)
    boot_seed=1991
    core=r[(r.sec==60)&r["mode"].eq("joint")&(r.subset==1)&~r.shuffle_order&~r.shuffle_labels&r.criterion.eq("direct")&
           r.trial.eq("natural")&r.clock.eq("wall")&r.rule.isin(["net","guard"])]
    measures=["day_equal","coverage","mae_delta","dd_delta","conditional_auc","brier"]
    core.groupby(["kind","arch","shared","rule","fold"])[measures].agg(["mean","min","max","count"]).to_csv(output/"core_transfer.csv")
    match=["kind","arch","rule","fold","seed"]
    main=core[(core.kind!="hurdle")|~core.shared].set_index(match)
    controls=r[r.rule.isin(["net","guard"])].merge(main[["day_equal","coverage"]].reset_index(),on=match,how="left",suffixes=("","_natural"))
    controls["increment_vs_main"]=controls.day_equal-controls.day_equal_natural
    controls["coverage_change"]=controls.coverage-controls.coverage_natural
    comp=controls.groupby(["kind","arch","rule","mode","sec","subset","shuffle_order","shuffle_labels","criterion","trial","clock","shared"],dropna=False).agg(
        paired_runs=("increment_vs_main","count"),folds=("fold","nunique"),mean_change=("increment_vs_main","mean"),floor_change=("increment_vs_main","min"),
        avg_net=("day_equal","mean"),avg_coverage=("coverage","mean"),mean_coverage_diff=("coverage_change","mean")).reset_index()
    comp.to_csv(output/"feature_target_history_ablations.csv",index=False)
    curves=r[(r.kind=="direct")&(r.sec==60)&r["mode"].eq("joint")&~r.shuffle_order&~r.shuffle_labels&r.criterion.eq("direct")&
             r.trial.eq("natural")&r.rule.isin(["net","guard"])&(r.seed==171)]
    curves.groupby(["arch","rule","subset"]).agg(fold_n=("fold","nunique"),mean_fit_rows=("train_n","mean"),
        mean_sessions_gain=("day_equal","mean"),worst_month=("day_equal","min"),best_month=("day_equal","max"),
        mean_active=("coverage","mean")).reset_index().to_csv(output/"learning_curve.csv",index=False)
    power=root/"weak_power"/"results.csv"
    if power.is_file():
        q=pd.read_csv(power)
        q.groupby(["arch","groups","effect_r"]).agg(seeds=("seed","nunique"),auc=("true_pattern_auc","mean"),
            recovered=("recovered_fraction","mean"),min_recovered=("recovered_fraction","min"),
            expected=("true_expected_per_origin","mean"),realized=("noisy_observed_per_origin","mean")).to_csv(output/"synthetic_power.csv")
    joined={}
    families=r[r.rule.eq("net")].groupby("kind")
    for k,g in families:
        joined[k]=dict(fits=len(g),sum_gpu_training_wall_s=g.seconds.sum(),families=g.family.nunique(),chronological_months=g.fold.nunique())
    save_json(output/"receipt.json",dict(fits=joined,coverage="Development-only, no final lookup. Sums of fit seconds exclude tape extraction and evaluation."))
    inventory=[]
    for group in ["cv","binary_cv","hurdle_cv","transfer_cv","native_clock_cv","set_teacher_cv","pair_rank_cv"]:
        for result in (root/group).glob("*/*/scored.json"):
            rec=json.loads(result.read_text())
            cfg=rec["cfg"]
            if cfg["epochs"]<15:continue
            fit=json.loads((result.parent/"complete.json").read_text())
            inventory.append(dict(group=group,arch=cfg["arch"],fold=rec["fold"],seed=cfg["seed"],
                config_family=M.signature({k:v for k,v in cfg.items() if k!="seed"}),epochs=fit["epochs"],seconds=fit["seconds"]))
    inv=pd.DataFrame(inventory)
    inv.to_csv(output/"all_market_fit_inventory.csv",index=False)
    inv.groupby("group").agg(fits=("fold","size"),families=("config_family","nunique"),seeds=("seed","nunique"),
        optimizer_epochs=("epochs","sum"),fit_seconds=("seconds","sum")).to_csv(output/"all_market_fit_counts.csv")
    return joined


def teacher_comparison(root,output):
    output.mkdir(exist_ok=True,parents=True)
    runs={}
    bymonth=[]
    paths=list((root/"set_teacher_cv").glob("*/*/scored.json"))+list((root/"pair_rank_cv").glob("*/*/scored.json"))
    for f in paths:
        cfg=json.loads(f.read_text())["cfg"]
        arch,obj,seed=cfg["arch"],cfg["objective"],cfg["seed"]
        fold=f.parent.name
        runs[(arch,obj,seed,fold)]=pd.read_csv(f.parent/"model_daily.csv").set_index("date")
        rows=pd.read_csv(f.parent/"metrics.csv")
        rows["arch"],rows["objective"],rows["seed"],rows["fold"]=arch,obj,seed,fold
        bymonth.append(rows)
    if not runs:return []
    pd.concat(bymonth,ignore_index=True).to_csv(output/"teacher_fold_outcomes.csv",index=False)
    groups=sorted({(a,b) for a,b,_,_ in runs})
    rows=[]
    rng=np.random.default_rng(49781)
    for arch,obj in groups:
        completed={s for a,b,s,_ in runs if a==arch and b==obj and all((arch,obj,s,f) in runs for f in T.FOLDS)}
        if not completed:continue
        parts=[]
        refs=[]
        for s in sorted(completed):
            for f in T.FOLDS:
                p=runs[(arch,obj,s,f)].copy()
                p["seed"]=s
                parts.append(p)
                if (arch,"onehot_exact",s,f) in runs:
                    r=runs[(arch,"onehot_exact",s,f)].copy()
                    r["seed"]=s
                    refs.append(r)
        dd=pd.concat(parts).groupby(level="date").mean()
        d=dd.delta.to_numpy()
        ix=rng.integers(0,len(d),(4000,len(d)))
        bs=d[ix].mean(1)
        row=dict(arch=arch,objective=obj,complete_seeds=len(completed),sessions=len(d),day_equal=d.mean(),
            ci025=np.quantile(bs,.025),ci975=np.quantile(bs,.975),switch_fraction=dd.selected.mean(),
            hit_exact=dd.hit.mean(),hit_010r=dd.near_hit.mean(),mean_regret=dd.regret.mean(),strict=dd.strict.mean(),
            favorable=dd.favorable.mean(),mae_delta=dd.mae.mean())
        if len(refs)==len(parts):
            ref=pd.concat(refs).groupby(level="date").mean().reindex(dd.index)
            diff=d-ref.delta.to_numpy()
            bs=diff[ix].mean(1)
            row.update(versus_onehot=diff.mean(),versus_onehot_ci025=np.quantile(bs,.025),versus_onehot_ci975=np.quantile(bs,.975))
        rows.append(row)
    pd.DataFrame(rows).to_csv(output/"teacher_target_comparison.csv",index=False)
    return rows


def activation_comparison(root):
    source=root/"development_activation"
    out=source/"paired_estimates"
    out.mkdir(exist_ok=True)
    dec=pd.read_parquet(source/"oof_choices.parquet")
    meta=pd.concat([pd.read_parquet(root/"tapes"/d/"meta.parquet",columns=KEY+["gate_ns","risk","relative_position"])
        for d in sorted(dec.date.unique())],ignore_index=True)
    if not dec[KEY].equals(meta[KEY]):raise ValueError("Mismatched activation OOF keys")
    raw=M.read_raw(meta)
    clock=U.populations(meta)["executable_clock"]
    rng=np.random.default_rng(7761)
    result=[]
    for role,ref in [("activation_times_conditional_delta","hard"),("direct_delta","hard"),("activation_top_quintile_only","hard"),
                     ("activation_times_conditional_delta","direct_delta")]:
        a=dec["take_"+role].to_numpy().astype(int)*ORDERS.index("tight")
        b=dec["take_"+ref].to_numpy().astype(int)*ORDERS.index("tight")
        tag=role+"_vs_"+ref
        cs=pd.DataFrame(C.ci(meta,raw,a,b,out,tag)).set_index("metric")
        nd=raw[np.arange(len(a)),a,0]-raw[np.arange(len(a)),b,0]
        paired=np.isfinite(nd)
        by=pd.DataFrame(dict(date=meta.date,filled_gate=clock,known=clock&paired,net=np.where(clock&paired,nd,0.))).groupby("date").sum()
        z=by.net.to_numpy()
        bs=z[rng.integers(0,len(z),size=(4000,len(z)))].mean(1)
        result.append(dict(role=role,comparator=ref,sessions=len(by),switch_rate=np.mean(a!=b),common_dense=paired.sum(),
            dense_day_equal=cs.loc["net","day_equal"],dense_ci025=cs.loc["net","ci025"],dense_ci975=cs.loc["net","ci975"],
            clock_gates=by.filled_gate.sum(),clock_known=by.known.sum(),clock_total=z.sum(),clock_day=z.mean(),
            clock_ci025=np.quantile(bs,.025),clock_ci975=np.quantile(bs,.975)))
    pd.DataFrame(result).to_csv(out/"stages_and_clock.csv",index=False)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--output",type=Path)
    p.add_argument("--activation-only",action="store_true")
    p.add_argument("--teacher-only",action="store_true")
    a=p.parse_args()
    output=a.output or a.root/"development_report"
    if a.activation_only:print(activation_comparison(a.root))
    elif a.teacher_only:print(teacher_comparison(a.root,output))
    else:
        print(describe(a.root,output))
        teacher_comparison(a.root,output)
