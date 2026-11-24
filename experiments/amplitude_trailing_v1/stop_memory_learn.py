"""Economic ablations of mature absolute-price history at the live negative gate."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import stop_address_learn as address
from .build import sha256, write_json
from .stop_learn import summary


def feature_sets(d):
    current=address.families(d)
    generic=current["global"]
    coverage=generic+["near_coverage","prior_coverage"]
    recent=current["stop_all"]+["near_coverage","prior_coverage"]
    def history(place,window=""):
        return [c for c in d if c.startswith(f"{place}_{window}") and
                (c.startswith(f"{place}_near_") or c.startswith(f"{place}_prior_"))]
    return dict(generic=generic,coverage=coverage,recent_address=recent,
                true_near=coverage+history("true","near_"),true_prior=coverage+history("true","prior_"),
                true_life=coverage+history("true"),inner=coverage+history("inner"),outer=coverage+history("outer"),
                life_plus_address=recent+history("true"),inner_plus_address=recent+history("inner"),
                outer_plus_address=recent+history("outer"))


def predict(d,days,cfg):
    sets=feature_sets(d)
    if list(sets)!=cfg["models"]:raise ValueError("Feature registry and protocol disagree")
    records=[]
    for lower,upper in [("2026-02-01","2026-03-01"),("2026-03-01","2026-05-01")]:
        test_days=[day for day in days if lower<=day<upper]
        for i in range(0,len(test_days),5):
            group=test_days[i:i+5]
            tr=d[(d.date<group[0])&(d.active==1)&d.label.notna()]
            te=d[d.date.isin(group)&(d.active==1)]
            w=1/tr.groupby("origin_id").entry_id.transform("count")
            p=te[["entry_id","date","delay_s"]].copy();p["fit_before"]=group[0]
            for name,cols in sets.items():
                if len(set(cols))!=len(cols):raise ValueError(f"Repeated X in {name}")
                m=HistGradientBoostingRegressor(**cfg["model"]).fit(tr[cols],tr.label,sample_weight=w*(len(w)/w.sum()))
                p[name]=m.predict(te[cols])
            records.append(p)
    return pd.concat(records,ignore_index=True),sets


def signed_rows(d,acts):
    """Scoreable rows share support & paths; fixed hard is a valid baseline for every breach."""
    active=d.active==1
    ok=d.hard.notna()&d.grace.notna()&(~active|d.close.notna())
    net=pd.Series(np.select([acts=="hard",acts=="close"],[d.hard,d.close],default=d.grace),index=d.index)
    return net.where(ok), ok


def subgroups(d):
    live=(d.active==1)
    stable=d.stable_support.eq(True)&live
    equal=stable&d.all_places_observed.eq(True)
    return dict(all=pd.Series(True,index=d.index),live=live,stable=stable,stable_all_places=equal,
                other_live=live&~stable,prior_nine=d.prior_nine_date,other_dates=~d.prior_nine_date,
                march=d.date.str.startswith("2026-03"),april=d.date.str.startswith("2026-04"),
                long=d.side==1,short=d.side==-1)


def action_report(d,methods,cfg,days):
    d=d[d.canonical].reset_index(drop=True); rows=[]
    choices=address.variants(d,methods,cfg)
    masks=subgroups(d)
    for method,act in choices.items():
        cash,ok=signed_rows(d,act)
        for name,mask in masks.items():
            m=ok&mask
            report_days=[x for x in days if x in set(d.loc[mask,"date"])] if name in (
                        "prior_nine","other_dates","march","april") else days
            if not report_days:continue
            delta=cash[m]-d.loc[m,"hard"]
            daily=delta.groupby(d.loc[m,"date"]).sum().reindex(report_days,fill_value=0)
            rows.append(dict(delay_s=int(d.delay_s.iat[0]),method=method,subset=name,n=int(mask.sum()),
                             paired=int(m.sum()),active=int((m&(d.active==1)).sum()),
                             close=int(((act=="close")&m).sum()),net=float(cash[m].sum()),
                             hard_net=float(d.loc[m,"hard"].sum()),**summary(daily)))
    return pd.DataFrame(rows)


def paired(d,primary,comp,sets,cfg,days):
    """Same slots/counterfactuals, fixed date roster even for small support strata."""
    d=d[d.canonical].reset_index(drop=True);variants=address.variants(d,sets,cfg)
    real=variants[primary];ref=variants[comp]
    x,ok=signed_rows(d,real);y,_=signed_rows(d,ref)
    rows=[]
    for name,mask in subgroups(d).items():
        good=ok&mask
        dates=[v for v in days if v in set(d.loc[mask,"date"])] if name in (
                    "march","april","other_dates","prior_nine") else days
        if not dates:continue
        effect=(x[good]-y[good]).groupby(d.loc[good,"date"]).sum().reindex(dates,fill_value=0)
        rows.append(dict(delay_s=int(d.delay_s.iat[0]),primary=primary,control=comp,subset=name,
                    n_known=int(good.sum()),distinct_actions=int((good&(real!=ref)).sum()),**summary(effect)))
    return rows


def main():
    ap=argparse.ArgumentParser()
    for key in ("study","raw","memory","out"):ap.add_argument("--"+key,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((a.memory/"protocol.json").read_text())["cfg"]
    days=json.loads((a.raw/"protocol.json").read_text())["dates"]
    select_days=[d for d in days if "2026-02-01"<=d<"2026-03-01"];eval_days=[d for d in days if d>="2026-03-01"]
    raw=pd.concat([pd.read_parquet(a.raw/"days"/(day+".parquet"),filters=[("delay_s","in",[0,3])])
                   for day in days],ignore_index=True)
    life=pd.read_parquet(a.memory/"states.parquet")
    book={};sel=[];ev=[];all_data={};extra=[c for c in life if c not in ("date","gate_ns","stop_level","side")]
    for src in address.datasets(a.study,raw):
        delay=int(src.delay_s.iat[0])
        d=src.merge(life[extra],on=["entry_id","delay_s"],how="left",validate="1:1")
        if d.loc[d.active==1,"stable_support"].isna().any():raise ValueError("Active rows missing a history query")
        with threadpool_limits(limits=1):p,sets=predict(d,days,cfg)
        p.to_parquet(a.out/f"predictions_{delay}s.parquet",index=False)
        joined=d.merge(p.drop(columns=["date","delay_s"]),on="entry_id",how="left",validate="1:1")
        all_data[delay]=joined;book[delay]=sets
        sel.append(action_report(joined[joined.split=="selection"],sets,cfg,select_days))
        ev.append(action_report(joined[joined.split=="evaluation"],sets,cfg,eval_days))
    s=pd.concat(sel,ignore_index=True);e=pd.concat(ev,ignore_index=True)
    s.to_csv(a.out/"selection.csv",index=False);e.to_csv(a.out/"evaluation_by_support.csv",index=False)
    write_json(a.out/"features.json",book)
    eligible=s[s.subset=="all"];registered={}
    pools={"any":np.ones(len(eligible),bool),"generic_or_fixed":eligible.method.str.startswith(("generic@","coverage@","recent_address@"))|
           eligible.method.isin(["hard","grace","close_when_active"]),
           "true":eligible.method.str.startswith(("true_","life_plus_address@")),
           "counterplace":eligible.method.str.startswith(("inner","outer"))}
    contrasts=[]
    for name,mask in pools.items():
        best=eligible[mask].sort_values("lcb_score",ascending=False,kind="stable").iloc[0]
        delay=int(best.delay_s);method=best.method;d=all_data[delay];d=d[d.split=="evaluation"]
        row=e[(e.delay_s==delay)&(e.method==method)&(e.subset=="all")].iloc[0]
        registered[name]=dict(delay_s=delay,method=method,selection_delta=best.sum_delta,
            eval_metrics=row.to_dict(),matched_random=address.placebo(d,method,book[delay],cfg))
        if name=="true":
            # Within a fixed selected clock/threshold, isolate the address from increased model capacity.
            family,margin=method.split("@");sfx="@"+margin
            if family=="life_plus_address":
                comparators=["recent_address"+sfx,"inner_plus_address"+sfx,"outer_plus_address"+sfx]
            else:comparators=["coverage"+sfx,"inner"+sfx,"outer"+sfx]
            for comp in comparators:contrasts.extend(paired(d,method,comp,book[delay],cfg,eval_days))
    pd.DataFrame(contrasts).to_csv(a.out/"true_vs_controls.csv",index=False)
    write_json(a.out/"report.json",dict(status="COMPLETE",code_sha256=sha256(Path(__file__)),methods=registered,
                memory_receipt_sha256=sha256(a.memory/"receipt.json"),raw_receipt_sha256=sha256(a.raw/"receipt.json")))


if __name__=="__main__":main()
