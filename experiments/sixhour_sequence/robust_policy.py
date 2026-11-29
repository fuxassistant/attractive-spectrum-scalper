"""Weekly choice among operational risk limits using only six prior complete weeks."""
import argparse
import json

import numpy as np
import pandas as pd

from .dataset import OUT,RES
from .evaluate import select_account,summarize,weekly_view
from .robust_train import VARIANTS


def windows(frame,week,all_dates):
    counts=all_dates.groupby("week").size()
    candidates=counts[(counts.index<week)&(counts.index>=week-10)&counts.eq(5)].index
    keep=list(candidates[-6:])
    return keep,frame[frame.week.isin(keep)]


def decide(history,rules):
    if history.week.nunique()<6:
        return dict(median="wait",lower="wait"),[]
    options=[]
    for name,(cap,_) in rules.items():
        h=history[history.rule.eq(name)]
        if h.empty or h.cash.isna().any(): continue
        cash=np.sort(h.groupby("week").cash.sum().to_numpy())
        multi=(h.orders>=2).mean()
        active=h.orders.mean()>=2 and multi>=.5
        options.append(dict(rule=name,cap=cap,median=float(np.median(cash)),lower=float(cash[:3].mean()),
                            mean_orders=h.orders.mean(),multi_days=float(multi),active=active))
    eligible=[x for x in options if x["active"]]
    selected={}
    for goal,other in [("median","lower"),("lower","median")]:
        plausible=[x for x in eligible if x[goal]>1e-8]
        plausible.sort(key=lambda x:(-x[goal],-x[other],x["cap"],x["rule"]))
        selected[goal]=plausible[0]["rule"] if plausible else "wait"
    return selected,options


def apply(tag):
    pred=pd.read_parquet(OUT/("robust_"+tag+"_pred.parquet")).query("n==1")
    receipt=json.loads((OUT/("robust_"+tag+"_receipt.json")).read_text())
    thresh={r["seed"]:r for r in receipt["thresholds"]}
    raw=pd.read_parquet(OUT/"paths.parquet")
    cal=pd.read_csv(RES/"session_poi_profile/sessions.csv")[["day","split"]].query("split!='train'")
    extra=pd.read_parquet(RES/"sixhour_forward/inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    calendar=pd.concat([cal,extra],ignore_index=True).sort_values("day")
    calendar["week"]=pd.to_datetime(calendar.day).dt.to_period("W-SUN")
    stats=[];weeks=[];decisions=[];daily_rows=[];choices=[]
    g0=raw.merge(pred,on=["id","day","signal","n","split"],validate="one_to_many")
    for seed,g in g0.groupby("seed"):
        g=g.reset_index(drop=True)
        g["week"]=pd.to_datetime(g.day).dt.to_period("W-SUN")
        th=thresh[seed]
        confirmations=dict(all=np.ones(len(g),bool),ret25=g.returned.ge(th["returned_q25"]).to_numpy(),
                           ret75=g.returned.ge(th["returned_q75"]).to_numpy(),
                           positive25=g.profit4.ge(th["profit4_q25"]).to_numpy())
        rules={f"{name}_c{cap}":(cap,mask) for name,mask in confirmations.items() for cap in [4,8]}
        day_rules=[];parts={}
        for name,(cap,mask) in rules.items():
            portion=g[mask].copy()
            portion["pnlX"]=portion["pnl"+str(cap)];portion["endX"]=portion["end"+str(cap)]
            _,daily=select_account(portion,calendar.day,"X")
            daily=daily.reset_index().merge(calendar,on="day",validate="one_to_one")
            day_rules.append(daily.assign(rule=name))
            parts[name]=portion
        hist=pd.concat(day_rules,ignore_index=True)
        chosen={"median":[],"lower":[]}
        wait=g.iloc[:0].assign(pnlX=np.nan,endX=-1)
        parts["wait"]=wait
        for week in sorted(calendar.week.unique()):
            earlier,sample=windows(hist,week,calendar)
            picks,candidates=decide(sample,rules)
            for v in candidates: choices.append(dict(variant=tag,seed=seed,week=str(week),**v))
            for method,name in picks.items():
                part=parts[name]
                chosen[method].append(part[part.week.eq(week)])
                decisions.append(dict(variant=tag,seed=seed,week=str(week),method=method,chosen=name,
                    history_weeks=len(earlier),history_first=str(earlier[0]) if earlier else "",
                    history_last=str(earlier[-1]) if earlier else "",eligible=sum(x["active"] for x in candidates)))
        for method,blocks in chosen.items(): parts["select_"+method]=pd.concat(blocks,ignore_index=True)
        for name,v in parts.items():
            for split,dates in calendar.groupby("split"):
                proposed=v[v.split.eq(split)]
                summary,d,w=summarize(proposed,dates.day,"X")
                keys=dict(variant=tag,seed=seed,split=split,rule=name)
                stats.append(dict(**keys,**summary))
                weeks.append(w.rename_axis("week").reset_index().assign(**keys))
                if name in ["ret25_c4","select_median","select_lower"]:
                    daily_rows.append(d.reset_index().assign(**keys))
        print(tag,seed,flush=True)
    pd.DataFrame(stats).to_csv(OUT/("robust_"+tag+"_accounts.csv"),index=False)
    pd.concat(weeks,ignore_index=True).to_csv(OUT/("robust_"+tag+"_weekly.csv"),index=False)
    pd.concat(daily_rows,ignore_index=True).to_csv(OUT/("robust_"+tag+"_daily.csv"),index=False)
    pd.DataFrame(decisions).to_csv(OUT/("robust_"+tag+"_decisions.csv"),index=False)
    pd.DataFrame(choices).to_csv(OUT/("robust_"+tag+"_candidates.csv"),index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("variant",choices=VARIANTS);apply(cli.parse_args().variant)
