"""Paired address ablation with same-budget temporal donor controls and sealed decisions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from . import address_learning as learn, profit_search as ps
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256

CHOICE_KEYS=["date"]+learn.KEY


def ranking(search):
    candidates=[]
    for f in sorted(search.glob("trial_*.parquet")):
        trial=pd.read_parquet(f)
        for keys,g in trial.groupby(["name","seed","depth","norm","tradeoff","margin"]):
            candidates.append(dict(zip(["name","seed","depth","norm","tradeoff","margin"],keys),
                                   score=ps.balanced_score(g),trial=int(f.stem[-3:])))
    ranked=pd.DataFrame(candidates).sort_values(["score","trial","margin"],ascending=[False,True,False])
    # Null and true address families receive the same number of fully evaluated hyperparameter settings.
    full=ranked.groupby(["name","seed"]).trial.transform("nunique").eq(4)
    eligible=ranked[full]
    winners=eligible.groupby(["name","seed"],sort=False).head(1)
    return ranked,winners


def freeze(search,out):
    out.mkdir(parents=True,exist_ok=False)
    ranked,winners=ranking(search)
    if not set(learn.SETS[:-1]).issubset(set(winners.name)):
        raise ValueError("Incomplete actual-feature comparisons")
    ranked.to_csv(out/"development_ranking.csv",index=False)
    winners.to_csv(out/"development_family_best.csv",index=False)
    real=winners[winners.name.ne("rotated")].sort_values("name")
    full=float(real.loc[real.name.eq("full"),"score"].iloc[0])
    null=winners[winners.name.eq("rotated")].score.to_numpy()
    alignment={"real_score":full,"complete_control_seeds":len(null),"null_ge":int((null>=full).sum()),
               "rank_fraction_plus_one":float((1+(null>=full).sum())/(len(null)+1)) if len(null) else None,
               "null_median":float(np.median(null)) if len(null) else None,
               "incomplete_seed_trials":int(ranked[ranked.name.eq("rotated")].trial.nunique()-4*len(null))}
    spec={"source":sha256(Path(__file__)),"search_code":sha256(Path(learn.__file__)),
          "ranking":sha256(out/"development_ranking.csv"),"true_vs_rotated":alignment,
          "families":real.to_dict("records"),"reference":"full vs base is primary; other feature groups are diagnostic",
          "frozen_source":sha256(search/"protocol.json")}
    write_json(out/"frozen.json",spec)


def seal(study,address,out):
    if (out/"choices.parquet").exists():
        raise FileExistsError("Already sealed")
    cfg=json.loads((out/"frozen.json").read_text())
    if sha256(Path(learn.__file__))!=cfg["search_code"] or sha256(Path(__file__))!=cfg["source"]:
        raise ValueError("Implementation changed")
    train=learn.data(study,address)
    x=learn.data(study,address,eval_days=True,include_outcomes=False)
    decisions=x[CHOICE_KEYS+["organizer","phase"]].copy()
    for spec in cfg["families"]:
        name=spec["name"]
        pred=learn.train_predict(train,x,name,0,spec["depth"],spec["norm"],out/(name+".cbm"))
        policies=learn.policies(pred)
        pick=next(ch for weight,margin,ch in policies if weight==spec["tradeoff"] and margin==spec["margin"])
        decisions[name]=pick
    decisions.to_parquet(out/"choices.parquet",index=False)
    write_json(out/"sealed.json",{"choices":sha256(out/"choices.parquet"),"freeze":sha256(out/"frozen.json"),
                                 "n":len(decisions),"range":[min(x.date),max(x.date)]})


def score(study,address,out):
    if (out/"summary.csv").exists():
        raise FileExistsError("Already scored")
    sealinfo=json.loads((out/"sealed.json").read_text())
    if sha256(out/"choices.parquet")!=sealinfo["choices"] or sha256(out/"frozen.json")!=sealinfo["freeze"]:
        raise ValueError("Choices have changed")
    choices=pd.read_parquet(out/"choices.parquet")
    columns=CHOICE_KEYS+[v+"_"+a for v in ("net","dd","mae") for a in ps.ARMS]
    all_labels=[]
    for date,g in choices.groupby("date"):
        rows=pd.read_parquet(study/"days"/(date+".parquet"),columns=columns)
        all_labels.append(rows[rows.gate_ns.ge(0)])
    all_labels=pd.concat(all_labels,ignore_index=True)
    merge=choices.merge(all_labels,on=CHOICE_KEYS,how="inner",validate="one_to_one")
    if len(merge)!=len(choices):
        raise ValueError("Missing outcomes")
    daily=[]
    for role in learn.SETS[:-1]:
        daily.append(ps.daily(merge,merge[role].to_numpy()).assign(role=role))
    days=pd.concat(daily,ignore_index=True)
    days.to_csv(out/"evaluation_days.csv",index=False)
    account=merge[merge.organizer].copy()
    raw=ps.arrays(account)[0]
    row=np.arange(len(account))
    account["net_hard"]=raw[:,0]
    for role in learn.SETS[:-1]:
        account["net_"+role]=raw[row,account[role].to_numpy()]
    account[CHOICE_KEYS+["phase"]+[c for c in account if c.startswith("net_") and c[4:] in learn.SETS+["hard"]]].to_parquet(out/"account_gates.parquet",index=False)
    summary=[]
    for role in learn.SETS[:-1]:
        for reference in ["hard","base"]:
            diff=account["net_"+role]-account["net_"+reference]
            tmp=account[["date","phase"]].assign(delta=diff)
            daily=tmp.groupby(["date","phase"]).delta.sum().unstack(fill_value=0)
            # Each column is a distinct portfolio; six-phase average is one account equivalent.
            per_day=daily.reindex(columns=range(6),fill_value=0).fillna(0).mean(axis=1).to_numpy()
            rng=np.random.default_rng(7309)
            ci=np.quantile(per_day[rng.integers(0,len(per_day),(10000,len(per_day)))].sum(1),[.025,.975])
            summary.append(dict(role=role,reference=reference,gates=len(diff),known_pairs=int(diff.notna().sum()),
                mean_account_delta=per_day.sum(),ci_low=ci[0],ci_high=ci[1],min_phase=float(daily.sum().min()),
                max_phase=float(daily.sum().max()),different_vs_base=int(account[role].ne(account.base).sum())))
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    write_json(out/"receipt.json",{"seal":sha256(out/"sealed.json"),"summary":sha256(out/"summary.csv")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["freeze","seal","score"])
    for arg in ["study","address","search","out"]:p.add_argument(arg,type=Path)
    a=p.parse_args()
    if a.mode=="freeze":freeze(a.search,a.out)
    elif a.mode=="seal":seal(a.study,a.address,a.out)
    else:score(a.study,a.address,a.out)
