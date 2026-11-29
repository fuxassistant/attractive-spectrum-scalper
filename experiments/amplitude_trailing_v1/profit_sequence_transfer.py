"""Bias from duplicated gates and oversampling versus a non-overlapping fixed trading clock.

The alternative estimand maximizes per-session incremental USD/oz on primary 0.50-target
sequential slots. Original dense all-gate selection remains a separate declared role.
"""
import argparse
import json
from pathlib import Path

from . import profit_sequence_binary as B
from . import profit_sequence_model as M
from . import profit_sequence_select as S
from . import profit_sequence_train as T
from . import profit_sequence_portfolio as PF
from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,save_json
import numpy as np
import pandas as pd


def populations(meta):
    m=meta.reset_index(drop=True)
    seed_hash=pd.util.hash_pandas_object(m[KEY],index=False).to_numpy(dtype=np.uint64)
    cells=m[["date","gate_ns"]].copy()
    cells["priority"]=seed_hash
    unique=cells.priority.eq(cells.groupby(["date","gate_ns"]).priority.transform("min")).to_numpy()
    # Independently reconstruct nearest edge from that candidate's signed normalized position.
    position=np.where(m.side.eq(1),m.relative_position,1-m.relative_position)
    side=np.where(position<=.5,1,-1)
    geometry=m.scale_s.eq(360).to_numpy()&(m.side.to_numpy()==side)&m.target_frac.eq(.5).to_numpy()
    seconds=(m.origin_ns.to_numpy()//10**9)%86400
    primary=geometry&((seconds-(8*3600+15*60))%720==0)
    return dict(dense=np.ones(len(m),bool),unique_gate=unique,nearest_geometry=geometry,executable_clock=primary)


def fit_masks(meta,fit,inner,method):
    active=populations(meta)[method]
    return fit[active[fit]],inner[active[inner]]


def run_fits(root,device,methods,seeds,arches):
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    meta,seq=M.read_x(dates,root)
    raw=M.read_raw(meta)
    y,known=M.targets(raw,meta.risk.to_numpy())
    pops=populations(meta)
    for seed in seeds:
        for method in methods:
            for arch in arches:
                cfg=T.model_config(arch,seed=seed,objective="usd_binary",population=method)
                for fold,(start,end) in T.FOLDS.items():
                    dest=root/"transfer_cv"/(arch+"-"+M.signature(cfg))/fold
                    if (dest/"scored.json").exists():
                        continue
                    fit,inner,val=T.split_indices(meta,known,start,end,1)
                    fit,inner=fit[pops[method][fit]],inner[pops[method][inner]]
                    model=B.binary_fit(meta,seq,y,fit,inner,cfg,dest,device)
                    p,_=B.predict(meta,seq,val,cfg,model,device)
                    prior=T.fit_prior(meta,raw,y,fit)
                    stats,_,actions=T.metrics(meta.iloc[val],raw[val],p,y[val],known[val],prior)
                    result=meta.iloc[val][KEY+["gate_ns"]].reset_index(drop=True)
                    for mode,a in actions.items():
                        result["arm_"+mode]=a
                        result["delta_"+mode]=raw[val,a,0]-raw[val,0,0]
                    result.to_parquet(dest/"blocked_decisions.parquet",index=False)
                    pd.DataFrame(stats).to_csv(dest/"summary.csv",index=False)
                    save_json(dest/"scored.json",dict(cfg=cfg,fold=fold,fit_n=len(fit),inner_n=len(inner),
                        outer_gates=len(val),outer_primary_gates=int(pops["executable_clock"][val].sum())))
                    print("transfer",method,arch,seed,fold,len(fit),len(inner),flush=True)


def observed_portfolio_keys(dates,meta):
    slots=PF.sequential_inputs(SOURCE,dates)
    wanted=slots[slots.gate_ns.ge(0)&slots.target_frac.eq(.50)]
    keys=wanted[KEY].merge(meta.reset_index(names="idx")[KEY+["idx"]],on=KEY,validate="one_to_one")
    if len(keys)!=len(wanted):
        raise ValueError("Fixed-clock gates missing")
    mask=np.zeros(len(meta),bool)
    mask[keys.idx.to_numpy()]=True
    return mask


def choose(root,out,selection):
    """Select only three-seed binary families (plus hard/tight), using precisely one executable schedule."""
    previous=json.loads((selection/"model_selection.json").read_text())
    family_records=[r for r in S.catalog(root) if r["kind"]=="binary" and r["eligible"]]
    for p in (root/"transfer_cv").glob("*/*/scored.json"):
        info=json.loads(p.read_text())
        cfg=info["cfg"]
        family_records.append(dict(kind="binary",family=S.family_id(cfg,"binary"),fold=info["fold"],path=p.parent,cfg=cfg,eligible=True))
    specs={}
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if "2025-12-01"<=d<"2026-03-01"]
    meta=pd.concat([pd.read_parquet(root/"tapes"/d/"meta.parquet",columns=KEY+["gate_ns","relative_position","risk"]) for d in dates],ignore_index=True)
    true_primary=observed_portfolio_keys(dates,meta)
    pops=populations(meta)
    if not np.array_equal(true_primary,pops["executable_clock"]):
        raise ValueError("Nearest-edge primary gate reconstruction disagrees with native source schedule")
    raw=M.read_raw(meta)
    complete=np.isfinite(raw).all((1,2))
    out.mkdir(exist_ok=True,parents=True)
    daily=[]
    def account(candidate,arms):
        delta=raw[np.arange(len(raw)),arms,0]-raw[:,0,0]
        for pop,mask in pops.items():
            sub=meta[["date"]].copy()
            sub["present"]=mask
            sub["known"]=mask&complete
            sub["active"]=mask&(arms!=0)
            sub["net"]=np.where(mask&complete,delta,0.)
            z=sub.groupby("date").sum().reindex(dates,fill_value=0).reset_index()
            z["candidate"]=candidate
            z["population"]=pop
            daily.append(z)
    account("HARD",np.zeros(len(meta),int))
    account("TIGHT",np.full(len(meta),ORDERS.index("tight")))
    families={}
    for r in family_records:
        families.setdefault(r["family"],[]).append(r)
    for fid,group in families.items():
        seeds={s for s in (171,719,1381) if all(any(u["fold"]==v and u["cfg"]["seed"]==s for u in group) for v in T.FOLDS)}
        if seeds!={171,719,1381}:
            continue
        cfg=group[0]["cfg"]
        for mode in ["net","guard"]:
            parts=[]
            for fold in T.FOLDS:
                g=[p for p in group if p["fold"]==fold and p["cfg"]["seed"] in seeds]
                selected=[]
                f=None
                for info in g:
                    f=pd.read_parquet(info["path"]/"blocked_decisions.parquet",columns=KEY+["arm_"+mode])
                    selected.append(f["arm_"+mode].to_numpy())
                f=f[KEY].copy()
                f["chosen"]=S.majority(selected)
                parts.append(f)
            actions=pd.concat(parts,ignore_index=True)
            if not meta[KEY].equals(actions[KEY]):
                raise ValueError("OOF order mismatch")
            nm=fid+"__"+mode
            specs[nm]=dict(configs=[dict(cfg,seed=s) for s in sorted(seeds)],kind="binary",rule=mode,eligible=True,vote_seeds=sorted(seeds))
            account(nm,actions.chosen.to_numpy())
    if not specs:
        raise ValueError("No complete three-seed binary transfer families")
    panel=pd.concat(daily,ignore_index=True)
    panel.to_parquet(out/"oof_cohort_days.parquet",index=False)
    summaries=panel.groupby(["candidate","population"]).agg(paired_known=("known","sum"),gates=("present","sum"),sessions=("date","nunique"),
        net_total=("net","sum"),net_day=("net","mean"),active=("active","sum")).reset_index()
    summaries["net_per_gate"]=summaries.net_total/summaries.paired_known
    summaries.to_csv(out/"oof_cohorts.csv",index=False)
    sequential=panel[panel.population.eq("executable_clock")]
    perf=sequential.groupby("candidate").net.mean()
    priority={"HARD":0,"TIGHT":1}
    def best(p):
        return sorted(p.index,key=lambda k:(-round(float(p[k]),8),priority.get(k,2),k))[0]
    winner=best(perf)
    # Expose optimizer flexibility: replicate previous-month-only selection on the next two months.
    nested=[]
    for lo,hi in list(T.FOLDS.values())[1:]:
        sub=sequential[sequential.date.lt(lo)]
        chosen=best(sub.groupby("candidate").net.mean())
        v=sequential[sequential.candidate.eq(chosen)&sequential.date.ge(lo)&sequential.date.lt(hi)].copy()
        v["selection_before"]=lo
        nested.append(v)
    pd.concat(nested).to_csv(out/"chronological_portfolio_choice.csv",index=False)
    matrix=sequential.pivot(index="date",columns="candidate",values="net").to_numpy()
    rng=np.random.default_rng(877)
    null=np.concatenate([(rng.choice([-1.,1.],size=(200,len(matrix)))@matrix/len(matrix)).max(1) for _ in range(25)])
    result=dict(candidate=winner,spec=specs.get(winner),n_candidates=len(perf),roles_from_dense=previous["roles"],
        primary_fraction=.50,scale_s=360,gate_rows=int(true_primary.sum()),days=len(dates),
        mean_daily_delta_usd=float(perf[winner]),null_q95=float(np.quantile(null,.95)),
        p_search=(1+np.count_nonzero(null>=perf[winner]-1e-9))/(len(null)+1))
    save_json(out/"portfolio_selection.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["train","choose"])
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--device",default="cuda",choices=["cpu","cuda"])
    p.add_argument("--seeds",nargs="+",type=int,default=[171,719,1381])
    p.add_argument("--arch",nargs="+",default=["summary","cnn"])
    p.add_argument("--methods",nargs="+",default=["unique_gate","nearest_geometry","executable_clock"])
    p.add_argument("--selection",type=Path)
    args=p.parse_args()
    if args.command=="train":
        run_fits(args.root,args.device,args.methods,args.seeds,args.arch)
    else:
        print(choose(args.root,args.root/"transfer_selection",args.selection))
