"""Paired weekly teacher skill, common-account economics and frozen-score verification."""
from study import HERE, RUN, t, sources, sha
import json
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from analysis import metrics, block_intervals


sys.path.insert(0,str(RUN/"evaluation"))
import evaluate as ev


def source_audit(meta):
    src=pd.read_parquet(HERE/"teacher_inputs.parquet")
    base=src[src.known].merge(meta[["origin_id","y_break","dir15"]],on="origin_id",validate="one_to_one")
    records=[]
    for fold,g in [("all",base),*base.groupby("fold_id")]:
        out=dict(fold=fold,n=len(g),spearman=spearmanr(g.hgb,g.mamba).statistic,
                 pearson=g.hgb.corr(g.mamba),median_abs=float((g.mamba-g.hgb).abs().median()))
        for role in ["mamba","hgb"]:
            out.update({role+"_"+k:v for k,v in metrics(g.y_break.to_numpy(),g[role].to_numpy()).items()})
            # Diagnostic monotonic heuristic: a larger chance of a future opposite
            # brick might rank the first favorable touch below the first adverse one.
            out[role+"_direct_inverse_auc"] = metrics(g.dir15.to_numpy(),1-g[role].to_numpy())["auc"]
        records.append(out)
    pd.DataFrame(records).to_csv(HERE/"source_skill.csv",index=False)


def side_score(pred,meta):
    q=pred.merge(meta, on="origin_id", validate="many_to_one")
    week=[]
    pooling=[]
    for name,g in q.groupby("variant"):
        for horizon,key in [(5,"p_follow5"),(15,"p_follow"),(30,"p_follow30")]:
            for fold,h in g.groupby("fold_id"):
                week.append(dict(variant=name,horizon=horizon,fold=fold,
                    **metrics(h[f"dir{horizon}"].to_numpy(),h[key].to_numpy())))
            pooling.append(dict(variant=name,horizon=horizon,
                **metrics(g[f"dir{horizon}"].to_numpy(),g[key].to_numpy())))
    weekly=pd.DataFrame(week)
    weekly.to_csv(HERE/"weekly.csv",index=False)
    agg=weekly.groupby(["variant","horizon"],as_index=False).agg(week_ll=("ll","mean"),week_auc=("auc","mean"),week_brier=("brier","mean"))
    agg.merge(pd.DataFrame(pooling),on=["variant","horizon"]).to_csv(HERE/"summary.csv",index=False)
    contrasts=[]
    for seed in [2183,7321]:
        for l,r in [("mamba","empty"),("hgb","empty"),("mamba","hgb")]:
            g=weekly[weekly.horizon.eq(15)]
            g=g.pivot(index="fold",columns="variant",values="ll")
            gap=g[f"student_{l}_{seed}"]-g[f"student_{r}_{seed}"]
            p=pred.pivot(index="origin_id",columns="variant",values="p_follow")
            p1,p2=p[f"student_{l}_{seed}"],p[f"student_{r}_{seed}"]
            for scope,delta in [("all",gap),("after_first_week",gap.iloc[1:])]:
                lo,hi=block_intervals(delta)
                contrasts.append(dict(seed=seed,left=l,right=r,scope=scope,mean_week_ll_diff=delta.mean(),lo=lo,hi=hi,
                    better_weeks=int(delta.lt(0).sum()),equal_weeks=int(delta.eq(0).sum()),count=len(delta),
                    pooled_mean_abs_shift=(p1-p2).abs().mean(),action50_differences=int(((p1>=.5)!=(p2>=.5)).sum())))
    pd.DataFrame(contrasts).to_csv(HERE/"direction_pairs.csv",index=False)


def economics(pred):
    ledger=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    rows=[];heads=[];weeks=[]
    for variant,p in pred.groupby("variant"):
        data=ev.check_prediction(p,ledger,variant,False)
        ev.evaluate(data,variant,rows,heads,by_family=False)
        slots=data[data.common & data.follow.notna() & data.opp.notna()].copy()
        for rule,action in ev.select_rules(slots):
            if rule not in {"side50","confidence55","cash_head"}:continue
            slots["net"]=np.select([action==1,action==-1],[slots.follow,slots.opp],0.)
            slots["active"]=action!=0
            slots["action"]=action
            weeks.append(slots.groupby("week",as_index=False).agg(net=("net","sum"),active=("active","sum"))
                         .assign(variant=variant,rule=rule))
    full=pd.DataFrame(rows)
    full.to_parquet(HERE/"economics.parquet",index=False)
    full[full.week.eq("overall")].to_csv(HERE/"economics.csv",index=False)
    w=pd.concat(weeks,ignore_index=True)
    comps=[]
    for (rule,seed) in [(r,s) for r in w.rule.unique() for s in [2183,7321]]:
        p=w[w.rule.eq(rule)].pivot(index="week",columns="variant",values="net")
        for l,r in [("mamba","empty"),("hgb","empty"),("mamba","hgb")]:
            diff=p[f"student_{l}_{seed}"]-p[f"student_{r}_{seed}"]
            lo,hi=ev.ci(diff)
            comps.append(dict(seed=seed,left=l,right=r,rule=rule,delta_net=diff.sum(),lo=lo,hi=hi,
                              better_weeks=int(diff.gt(0).sum()),equal_weeks=int(diff.eq(0).sum())))
    pd.DataFrame(comps).to_csv(HERE/"economic_pairs.csv",index=False)


def replay(pred):
    t.DEVICE="cpu";t.HERE=HERE
    data=t.Archive()
    bank,_=sources(data)
    frozen=[]
    for name,g in pred.groupby("variant"):
        _,teacher,seed=name.split("_")
        folder=HERE/"runs"/name
        cfg=t.Config(**json.loads((folder/"config.json").read_text()))
        model,_=t.initialized(data,cfg)
        restored=[]
        ablated=[]
        g=g.reset_index(drop=True)
        for f in data.folds:
            fold=f["fold_id"]
            model.load_state_dict(torch.load(folder/f"gen_{fold:02d}.pt",map_location="cpu",weights_only=True))
            data.risk=bank[teacher]
            prefix=f["test_start_idx"]
            stop=f["test_stop"]
            restored.append(t.predict(data,model,prefix,stop,cfg))
            if teacher!="empty":
                data.risk=bank["empty"]
                ablated.append(t.predict(data,model,prefix,stop,cfg))
        same=pd.concat(restored,ignore_index=True)
        keys=["p_follow","p_reach","p_break","p_follow5","p_follow30","p_reach5","p_reach30","ev_follow","ev_invert"]
        np.testing.assert_array_equal(same.origin_id,g.origin_id)
        np.testing.assert_array_equal(same[keys].to_numpy(),g[keys].to_numpy())
        counter=pd.concat(ablated,ignore_index=True) if ablated else same
        yy=data.y_dir[data.folds[0]["test_start_idx"]:,1].numpy()
        weekly=[]
        for k,idx in g.groupby("fold_id").indices.items():
            a,b=same.p_follow.to_numpy()[idx],counter.p_follow.to_numpy()[idx]
            weekly.append(metrics(yy[idx],a)["ll"]-metrics(yy[idx],b)["ll"])
        low,hi=block_intervals(weekly)
        frozen.append(dict(variant=name,matches=len(g),max_abs_replay=0.,
           full_minus_neutral_week_ll=np.mean(weekly),lo=low,hi=hi,
           neutralized_side_changes=int(((same.p_follow>=.5)!=(counter.p_follow>=.5)).sum()),
           mean_abs_direct_probability_shift=float((same.p_follow-counter.p_follow).abs().mean())))
    pd.DataFrame(frozen).to_csv(HERE/"frozen_verification.csv",index=False)


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    pred=pd.read_parquet(HERE/"predictions.parquet")
    meta=pd.read_parquet(RUN/"data/meta.parquet")
    with np.load(RUN/"data/arrays.npz") as f:
        for i,h in enumerate([5,15,30]):meta[f"dir{h}"]=f["y_dir"][:,i]
        meta["y_break"]=f["y_break"]
    source_audit(meta)
    side_score(pred,meta[["origin_id","dir5","dir15","dir30"]])
    economics(pred)
    src=pd.read_parquet(HERE/"teacher_inputs.parquet")
    pivot_idx=meta.index[meta.fold_id.eq(10)].to_numpy()
    pos=int(pivot_idx[len(pivot_idx)//2])
    which=meta.iloc[pos]
    key=int(which.origin_id)
    values=src.set_index("origin_id").loc[key]
    ledger=pd.read_parquet(RUN/"evaluation/ledger.parquet").set_index("origin_id").loc[key]
    with np.load(RUN/"data/arrays.npz") as tensors:
        minutes=tensors["seq"][pos,-5:]
    columns=["move","range","close_location","log_volume","log_contracts_per_dollar","aggressor",
             "vwap_distance","log_effort_per_range","present"]
    last_minutes=[{k:float(v) if np.isfinite(v) else None for k,v in zip(columns,row)} for row in minutes]
    fold_spec=json.loads((RUN/"data/folds.json").read_text())[10]
    maturity=int(meta.label_available_ns.iloc[:fold_spec["train_stop"]].max())
    clean=lambda value:float(value) if np.isfinite(value) else None
    example=dict(origin_id=key,signal_utc=pd.Timestamp(which.signal_ns,unit="ns",tz="UTC").isoformat(),
        latest_prior_train_label_utc=pd.Timestamp(maturity,unit="ns",tz="UTC").isoformat(),
        fold=10,mechanic=which.family,body_usd=float(which.scale),side=int(which.side),
        available_history_minutes=int(which.available_history_minutes),last_five_observed_clock_minutes=last_minutes,
        mamba_prior=float(values.mamba),hgb_prior=float(values.hgb),
        break_outcome=clean(which.y_break),first_follow_15=clean(which.dir15),cash_follow=clean(ledger.follow),cash_invert=clean(ledger.opp),
        scores=dict(zip(pred[pred.origin_id.eq(key)].variant,pred[pred.origin_id.eq(key)].p_follow.astype(float))))
    (HERE/"example.json").write_text(json.dumps(example,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    replay(pred)
    print("End-to-end OOF validation",len(pred),"records",sha(HERE/"predictions.parquet"),flush=True)


if __name__=="__main__": main()
