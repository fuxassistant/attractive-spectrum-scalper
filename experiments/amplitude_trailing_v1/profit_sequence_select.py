"""Pre-March family comparison, seed-vote controllers, walk-forward selection and a search-null audit."""
import argparse
import hashlib
import json
from pathlib import Path

from . import profit_sequence_model as M
from . import profit_sequence_train as T
from .profit_sequence_data import DEST,SOURCE,KEY,ORDERS,save_json
import numpy as np
import pandas as pd


def family_id(cfg,kind):
    spec={k:v for k,v in cfg.items() if k!="seed"}
    return kind+"_"+M.signature(spec)


def _eligible(cfg):
    return (cfg.get("subset",1)==1 and not cfg.get("shuffle_labels") and not cfg.get("shuffle_order")
            and not cfg.get("substitute") and cfg.get("epochs",0)>=15)


def majority(stack):
    # Voting only among complete, same-budget fold replicates. Hard-stop wins a tie if tied for the lead.
    ids=np.asarray(stack)
    counts=np.stack([(ids==j).sum(axis=0) for j in range(len(ORDERS))],axis=1)
    return counts.argmax(axis=1)


def catalog(root):
    records=[]
    for kind,sub in [("direct","cv"),("hurdle","hurdle_cv"),("binary","binary_cv")]:
        for path in sorted((root/sub).glob("*/*/scored.json")):
            info=json.loads(path.read_text())
            cfg=info["cfg"]
            if cfg["epochs"]<15:
                continue
            rec=dict(kind=kind,family=family_id(cfg,kind),fold=info["fold"],path=path.parent,
                     cfg=cfg,eligible=_eligible(cfg))
            records.append(rec)
    return records


def calculate(root,out):
    records=catalog(root)
    folds=[]
    for name,(start,end) in T.FOLDS.items():
        dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if start<=d<end]
        meta=pd.concat([pd.read_parquet(root/"tapes"/d/"meta.parquet",columns=KEY+["gate_ns","risk"]) for d in dates],ignore_index=True)
        raw=M.read_raw(meta)
        known=np.isfinite(raw).all(axis=(1,2))
        folds.append((name,meta,raw,known))
    byfamily={}
    for r in records:
        byfamily.setdefault(r["family"],[]).append(r)
    daily=[]
    family_rows=[]
    lookup={}
    def record(name,fold,meta,raw,known,arm):
        d=raw[np.arange(len(raw)),arm,0]-raw[:,0,0]
        g=meta[["date"]].copy()
        g["delta"]=d
        g["armed"]=arm!=0
        g=g[known]
        day=g.groupby("date").agg(delta_per_gate=("delta","mean"),n=("delta","size"),net_delta_sum=("delta","sum"),coverage=("armed","mean")).reset_index()
        day["candidate"]=name
        day["fold"]=fold
        daily.append(day)
    for fold,meta,raw,known in folds:
        for role,armid in [("HARD",0),("TIGHT",ORDERS.index("tight"))]:
            record(role,fold,meta,raw,known,np.full(len(meta),armid))
    fixed_done=set()
    for fid,group in byfamily.items():
        seeds_by_fold=[{r["cfg"]["seed"] for r in group if r["fold"]==fold} for fold in T.FOLDS]
        seeds=sorted(set.intersection(*seeds_by_fold))
        cfg=group[0]["cfg"]
        family_rows.append(dict(family=fid,kind=group[0]["kind"],eligible=group[0]["eligible"],
            complete_seeds=len(seeds),fold_runs=len(group),config=json.dumps(cfg,sort_keys=True)))
        if not seeds:
            continue
        byfold={f:[r for r in group if r["fold"]==f and r["cfg"]["seed"] in seeds] for f in T.FOLDS}
        configs=[dict(cfg,seed=s) for s in seeds]
        for mode in ["net","guard"]:
            cname=fid+"__"+mode
            lookup[cname]=dict(kind=group[0]["kind"],configs=configs,rule=mode,
                               eligible=group[0]["eligible"],vote_seeds=seeds)
        for f,meta,raw,known in folds:
            frames=[]
            for record_ in byfold[f]:
                p=record_["path"]/"blocked_decisions.parquet"
                frame=pd.read_parquet(p,columns=KEY+["arm_net","arm_guard","arm_fixed_train"])
                if not frame[KEY].equals(meta[KEY]):
                    raise ValueError(f"Candidate key alignment failed: {p}")
                frames.append(frame)
            for mode in ["net","guard"]:
                arm=majority([f_["arm_"+mode].to_numpy() for f_ in frames])
                record(fid+"__"+mode,f,meta,raw,known,arm)
            if f not in fixed_done and group[0]["eligible"] and cfg["subset"]==1:
                record("FIXED_TRAIN",f,meta,raw,known,frames[0].arm_fixed_train.to_numpy())
                fixed_done.add(f)
    if not lookup:
        raise ValueError("No completed three-fold family")
    panel=pd.concat(daily,ignore_index=True)
    panel.to_parquet(out/"candidate_days.parquet",index=False)
    pd.DataFrame(family_rows).to_csv(out/"family_catalog.csv",index=False)
    scores=panel.groupby("candidate").agg(day_mean=("delta_per_gate","mean"),total_net_delta=("net_delta_sum","sum"),
        days=("date","size"),mean_coverage=("coverage","mean")).reset_index()
    monthly=panel.groupby(["candidate","fold"]).delta_per_gate.mean().unstack().reset_index()
    scores=scores.merge(monthly,on="candidate")
    scores["eligible"]=scores.candidate.map(lambda c:lookup.get(c,{"eligible":True})["eligible"])
    scores["adaptive"]=scores.candidate.isin(lookup)
    scores=scores.sort_values(["day_mean","candidate"],ascending=[False,True],kind="stable")
    scores.to_csv(out/"family_scores.csv",index=False)
    available=scores[scores.eligible].candidate.tolist()
    def winner(names,tbl):
        simple={"HARD":0,"TIGHT":1,"FIXED_TRAIN":2}
        return sorted(names,key=lambda c:(-round(float(tbl[c]),8),simple.get(c,3),c))[0]
    table=scores.set_index("candidate").day_mean
    selected=winner(available,table)
    adaptive=winner([c for c in available if c in lookup],table)
    best_deep=winner([c for c in available if c in lookup and lookup[c]["configs"][0]["arch"]!="summary"],table)
    best_bag=winner([c for c in available if c in lookup and lookup[c]["configs"][0]["arch"]=="summary"],table)
    causal=[]
    for i,f in enumerate(list(T.FOLDS)[1:],1):
        train=panel[panel.fold.isin(list(T.FOLDS)[:i])].groupby("candidate").delta_per_gate.mean()
        choice=winner(available,train)
        d=panel[(panel.fold==f)&(panel.candidate==choice)].copy()
        d["selected_from"]=",".join(list(T.FOLDS)[:i])
        causal.append(d)
    pd.concat(causal,ignore_index=True).to_csv(out/"nested_monthly_choice.csv",index=False)
    # Paired session sign-flip maximum is an empirical search-noise diagnostic, not a market price null.
    wide=panel[panel.candidate.isin(available)].pivot(index="date",columns="candidate",values="delta_per_gate")
    z=wide.to_numpy()
    if not np.isfinite(z).all():
        raise ValueError("Candidates scored on different dates")
    rng=np.random.default_rng(991)
    maximum=[]
    for _ in range(25):
        signs=rng.choice([-1.,1.],(200,len(z)))
        maximum.extend((signs@z/len(z)).max(axis=1))
    null=np.asarray(maximum)
    calendar_week=pd.to_datetime(wide.index).to_period("W").factorize()[0]
    week_max=[]
    for _ in range(25):
        s=rng.choice([-1.,1.],(200,int(calendar_week.max())+1))
        week_max.extend((s[:,calendar_week]@z/len(z)).max(axis=1))
    week_max=np.asarray(week_max)
    roles=dict(hard="HARD",tight="TIGHT",fixed_train="FIXED_TRAIN",selected=selected,
               adaptive=adaptive,deep=best_deep,summary=best_bag)
    binary_names=[c for c in available if c in lookup and lookup[c]["kind"]=="binary"
                  and len(lookup[c]["vote_seeds"])>=3]
    if binary_names:
        roles["binary"]=winner(binary_names,table)
    replicated=[c for c in available if c in lookup and len(lookup[c]["vote_seeds"])>=3]
    if replicated:
        roles["replicated"]=winner(replicated,table)
    seven=[c for c in available if c in lookup and lookup[c]["kind"] in ("direct","hurdle")]
    if seven:
        roles["expert_base"]=winner(seven,table)
        roles["expert"]=roles["expert_base"]
    catalog_hash=hashlib.sha256((out/"family_catalog.csv").read_bytes()).hexdigest()
    result=dict(candidates=len(available),dates=len(wide),roles=roles,
        selected_configs={name: lookup[family] for name,family in roles.items() if family in lookup},
        mean_daily_gain={name:table[family] for name,family in roles.items() if name!="expert"},
        expert_scoring="Mechanical re-ranking is evaluated by separate fold replays; the base family rank alone does not give its payoff.",
        search_null_q50_q95_q99=np.quantile(null,[.5,.95,.99]).tolist(),
        search_null_fraction=(1+np.count_nonzero(null>=table[selected]-1e-12))/(1+len(null)),
        weekly_max_null_q95=np.quantile(week_max,.95),weeks=int(calendar_week.max())+1,
        weekly_search_null_fraction=(1+np.count_nonzero(week_max>=table[selected]-1e-12))/(1+len(week_max)),
        catalog_sha=catalog_hash,method="Every configuration must have three disjoint inference months; majority vote within common replicated seeds, compare day-equal matched-complete incremental net against hard. Tie-breaking on 8 decimal digits.")
    save_json(out/"model_selection.json",result)
    from .profit_sequence_stability import audit_rank
    audit_rank(out)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--name",default="selection")
    a=p.parse_args()
    path=a.root/a.name
    path.mkdir()
    result=calculate(a.root,path)
    print(result["candidates"],result["roles"],result["mean_daily_gain"],result["search_null_fraction"],flush=True)
