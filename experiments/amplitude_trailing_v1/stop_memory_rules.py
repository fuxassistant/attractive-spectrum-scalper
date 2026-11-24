"""Falsify a directional history rule using only completed prior local visits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build import HERE,sha256,write_json
from .stop_learn import summary


def rules(d,cfg):
    actions={"hard":np.zeros(len(d),bool),"grace":np.ones(len(d),bool)}
    eligible={}
    for place in ("true","inner","outer"):
        counts={};rates={}
        for win in ("near","prior"):
            n=np.expm1(d[f"{place}_{win}_directional_count"].fillna(0).to_numpy())
            x=n*d[f"{place}_{win}_reject_rate"].fillna(0).to_numpy()
            counts[win]=n;rates[win]=(x+2)/(n+4)
        counts["mixed"]=counts["near"]+counts["prior"]
        rates["mixed"]=(2*rates["near"]+rates["prior"])/3
        for win in rates:
            can=d.stable_support.to_numpy()&(counts[win]>=cfg["minimum_mature"]-1e-7)
            for threshold in cfg["gates"]:
                k=f"{place}_{win}@{threshold:.2f}";actions[k]=can&(rates[win]>=threshold)
                eligible[k]=can
    return actions,eligible


def dataset(study,life):
    x=pd.read_parquet(study/"stop_v1/states.parquet",columns=["entry_id","date","side","canonical",
                    "risk_unit","prior_nine_date","origin_id"])
    x=x[x.canonical].merge(life[life.delay_s==0].drop(columns=["date","side"]),on="entry_id",validate="1:1")
    target=pd.read_parquet(study/"stop_v1/payoffs.parquet",filters=[("guard","in",["hard","primary"])],
          columns=["entry_id","guard","target_fraction","latency_ms","net","mae"])
    def outcomes(latency,target_frac):
        z=target[(target.latency_ms==latency)&(target.target_fraction==target_frac)].pivot(index="entry_id",columns="guard",values=["net","mae"])
        z.columns=["_".join(cols) for cols in z.columns]
        return x.merge(z,on="entry_id",how="left",validate="1:1")
    return outcomes


def metric_rows(d,days,acts):
    unknown=d.net_hard.isna()|d.net_primary.isna()
    outcome=(d.net_primary-d.net_hard).to_numpy()
    harm=(d.mae_primary-d.mae_hard).to_numpy()
    sub={"all":np.ones(len(d),bool),"stable":d.stable_support,
         "stable_all_places":d.stable_support&d.all_places_observed,"other_dates":~d.prior_nine_date,
         "prior_nine":d.prior_nine_date,"march":d.date.str.startswith("2026-03"),"april":d.date.str.startswith("2026-04")}
    records=[]
    for name,act in acts.items():
        for tag,mask in sub.items():
            use=mask&~unknown;trade=use&act
            dates=[day for day in days if day in set(d.loc[mask,"date"])] if tag in ("march","april","prior_nine","other_dates") else days
            if not dates:continue
            by=pd.Series(outcome[trade],index=d.loc[trade,"date"]).groupby(level=0).sum().reindex(dates,fill_value=0)
            records.append(dict(model=name,subset=tag,n=int(mask.sum()),paired=int(use.sum()),chose_grace=int(trade.sum()),
                extra_adverse=float(harm[trade].sum()),gross_won=float(np.maximum(outcome[trade],0).sum()),
                gross_lost=float(np.minimum(outcome[trade],0).sum()),**summary(by)))
    return pd.DataFrame(records)


def placebo(d,acts,can,median_risk):
    z=d.copy()
    z["risk_high"]=z.risk_unit>=median_risk
    chosen=np.asarray(acts,bool);ok=z.net_hard.notna()&z.net_primary.notna()
    y=(z.net_primary-z.net_hard).to_numpy()
    rng=np.random.default_rng(491);res={}
    for name,mask,keys in [("day_side",ok,["date","side"]),("eligible_day_side_risk",ok&can,["date","side","risk_high"])]:
        ids=np.flatnonzero(mask);f=z.iloc[ids].reset_index(drop=True)
        groups=list(f.groupby(keys).indices.values());truth=chosen[ids];pay=y[ids];vals=[]
        for _ in range(500):
            select=truth.copy()
            for ix in groups:select[ix]=rng.permutation(truth[ix])
            vals.append(pay[select].sum())
        res[name]=dict(original=float(pay[truth].sum()),chose=int(truth.sum()),scored=len(f),
                       median=float(np.median(vals)),lo=float(np.quantile(vals,.025)),hi=float(np.quantile(vals,.975)),
                       original_percentile=float(np.mean(np.array(vals)<=pay[truth].sum()+1e-8)))
    return res


def main():
    p=argparse.ArgumentParser()
    for k in ("study","memory","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((HERE/"stop_memory_rules_protocol.json").read_text());write_json(a.out/"protocol.json",cfg)
    life=pd.read_parquet(a.memory/"states.parquet")
    outcomes=dataset(a.study,life)
    x=outcomes(100,.5)
    days=json.loads((a.study/"stop_address_v1/protocol.json").read_text())["dates"]
    sd=[d for d in days if "2026-02-01"<=d<"2026-03-01"];ed=[d for d in days if d>="2026-03-01"]
    tr=x[x.date.isin(sd)].reset_index(drop=True);te=x[x.date.isin(ed)].reset_index(drop=True)
    train,_=rules(tr,cfg);test,can=rules(te,cfg)
    s=metric_rows(tr,sd,train);e=metric_rows(te,ed,test)
    s.to_csv(a.out/"selection.csv",index=False);e.to_csv(a.out/"evaluation.csv",index=False)
    choices={}
    prior_risk=float(x[x.date<"2026-02-01"].risk_unit.median())
    for label,mask in (("any",s.model.str.startswith("true")|s.model.isin(["hard","grace"])),
                       ("true",s.model.str.startswith("true"))):
        best=s[(s.subset=="all")&mask].sort_values("lcb_score",ascending=False,kind="stable").iloc[0]
        method=best.model;row=e[(e.subset=="all")&(e.model==method)].iloc[0]
        choices[label]=dict(model=method,selection=best.sum_delta,evaluation=row.to_dict(),
                     random=placebo(te,test[method],can.get(method,np.ones(len(te),bool)),prior_risk))
    chosen=choices["true"]["model"];comparisons=[];stress=[]
    for lat in (100,250):
        for target in (.5,.85):
            g=outcomes(lat,target);g=g[g.date.isin(ed)].reset_index(drop=True);acts,_=rules(g,cfg)
            m=metric_rows(g,ed,{n:acts[n] for n in ("hard","grace",chosen,chosen.replace("true","inner"),chosen.replace("true","outer"))})
            m["latency_ms"]=lat;m["target_fraction"]=target;stress.append(m)
            ok=g.net_primary.notna()&g.net_hard.notna()
            for other in ("inner","outer"):
                name=chosen.replace("true",other)
                delta=(acts[chosen].astype(float)-acts[name].astype(float))*(g.net_primary-g.net_hard)
                for tag,mask in (("all",ok),("stable_all_places",ok&g.stable_support&g.all_places_observed)):
                    daily=delta[mask].groupby(g.loc[mask,"date"]).sum().reindex(ed,fill_value=0)
                    comparisons.append(dict(place=other,subset=tag,target_fraction=target,latency_ms=lat,
                        differing_actions=int(((acts[chosen]!=acts[name])&mask).sum()),**summary(daily)))
    pd.DataFrame(comparisons).to_csv(a.out/"true_minus_neighbor.csv",index=False)
    pd.concat(stress,ignore_index=True).to_csv(a.out/"stress.csv",index=False)
    write_json(a.out/"report.json",dict(status="COMPLETE",decisions=choices,median_training_risk=prior_risk,
            code_sha256=sha256(Path(__file__)),memory_receipt_sha256=sha256(a.memory/"receipt.json")))


if __name__=="__main__":main()
