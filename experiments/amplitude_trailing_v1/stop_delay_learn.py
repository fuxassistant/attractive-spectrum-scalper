"""Price-of-observation test: compare real decisions after paying for a delay."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .build import sha256,write_json
from .stop_learn import summary


PRICE=["delay_s","side","is_return","risk_unit","age_at_breach","init_penetration_R","init_peak_R",
       "init_drift5_R","full_width","ny_local_second","half_crossings","path_efficiency",
       "under_fraction","reclaim_count","worst_inside_R","best_inside_R","current_inside_R",
       "current_delta_R","current_giveback_R","spread_change","amend_activity"]


def predict(data,dates,cfg):
    out=[]
    for which in ("selection","evaluation"):
        ds=[d for d in dates if ("2026-02-01"<=d<"2026-03-01" if which=="selection" else d>="2026-03-01")]
        for j in range(0,len(ds),5):
            block=ds[j:j+5]
            tr=data[(data.active==1)&(data.date<block[0])&data.close_100.notna()&data.grace.notna()]
            te=data[data.date.isin(block)&(data.active==1)]
            y=tr.close_100-tr.grace
            weights=1/tr.groupby("origin_id").entry_id.transform("count")
            p=te[["entry_id","delay_s"]].copy()
            for family in cfg["families"]:
                cols=list(PRICE)
                if family=="flow":
                    cols += [n for n in tr.columns if (n.startswith(("flow_","book_","init_book_",
                        "init_flow","depth_top","change_"))) and n!="flow_available_ns"]
                model=HistGradientBoostingRegressor(**cfg["tree"])
                model.fit(tr[cols],y,sample_weight=weights*len(weights)/weights.sum())
                p[family]=model.predict(te[cols])
            p["fit_before"]=block[0]
            out.append(p)
    return pd.concat(out,ignore_index=True)


def schedules(g,cfg):
    groups=g.set_index(["entry_id","delay_s"]).sort_index()
    ids=np.sort(g.entry_id.unique())
    def mat(col):
        return groups[col].unstack("delay_s").reindex(index=ids,columns=cfg["delays_s"]).to_numpy()
    active=mat("active")==1
    shapes=active.shape
    # -1 means leave incumbent grace in force, -2 means immediately close hard at original breach.
    acts={"hard":np.full(len(ids),-2,int),"grace":np.full(len(ids),-1,int)}
    ensembles=dict(clock=active,under=active&(mat("current_inside_R")<=0))
    for family in cfg["families"]:
        for th in cfg["margins_usd"]:
            ensembles[f"{family}@{th:.2f}"]=active&(mat(family)>th)
    for name,close in ensembles.items():
        choices=["all",*map(str,cfg["delays_s"])] if name!="clock" else list(map(str,cfg["delays_s"]))
        for variant in choices:
            m=close.copy()
            if variant!="all":
                for k,t in enumerate(cfg["delays_s"]):
                    if t!=int(variant):m[:,k]=False
            ix=m.argmax(axis=1)
            acts[f"{name}/{variant}"]=np.where(m.any(axis=1),ix,-1)
    h=mat("hard")[:,0]; gr=mat("grace")[:,0]
    cp=mat("close_100");stress=mat("close_250")
    # Explicit common comparison. If a delayed supported order could be unpriceable,
    # leave it unknown for every competitor, and report population attrition.
    known=np.isfinite(h)&np.isfinite(gr)&~((~np.isfinite(cp)|~np.isfinite(stress))&active).any(axis=1)
    info=groups.xs(cfg["delays_s"][0],level="delay_s").reindex(ids)
    return ids,info,acts,active,h,gr,cp,stress,known


def results(g,dates,cfg):
    ids,info,acts,active,hard,gr,cp,stress,known=schedules(g,cfg)
    rows=[]
    chosen_per={}
    for label,choice in acts.items():
        pay=np.where(choice==-2,hard,np.where(choice==-1,gr,cp[np.arange(len(ids)),np.maximum(choice,0)]))
        stresspay=np.where(choice<0,pay,stress[np.arange(len(ids)),np.maximum(choice,0)])
        delta=pay-hard
        series=pd.Series(delta[known],index=info.date.to_numpy()[known])
        daily=series.groupby(level=0).sum().reindex(dates,fill_value=0.)
        rows.append(dict(model=label,common_known=int(known.sum()),total=len(ids),
                         delayed_closes=int(((choice>=0)&known).sum()),stress_250_delta=float((stresspay-hard)[known].sum()),
                         conditional_net=float(pay[known].sum()),hard_net=float(hard[known].sum()),**summary(daily)))
        chosen_per[label]=(choice,delta,daily)
    return pd.DataFrame(rows),chosen_per,(ids,info,active,hard,gr,cp,known)


def control(data,choice,cfg):
    ids,info,active,h,gr,cp,known=data
    if np.all(choice==-2):return dict(interpretation="hard constant; no discretionary close decisions")
    ix=np.flatnonzero(known)
    rng=np.random.default_rng(4367)
    vals=[]
    grp=info.iloc[ix].groupby(["date","side"]).indices
    for repeat in range(200):
        alt=np.full(len(h),-1,int)
        # Last eligible states assigned first, so randomizing an early close cannot
        # exhaust the risk set of later closes. This is an offline placebo only.
        for local in grp.values():
            rows=ix[local]
            for k in reversed(range(len(cfg["delays_s"]))):
                n=int(np.sum(choice[rows]==k))
                pool=rows[(alt[rows]==-1)&active[rows,k]]
                if n>len(pool):raise ValueError("Infeasible matched risk set")
                if n:alt[rng.choice(pool,n,replace=False)]=k
        net=np.where(alt<0,gr,cp[np.arange(len(h)),np.maximum(alt,0)])
        vals.append((net-h)[known].sum())
    realized=np.where(choice<0,gr,cp[np.arange(len(h)),np.maximum(choice,0)])
    eff=(realized-h)[known].sum()
    return dict(real=float(eff),median=float(np.median(vals)),low=float(np.quantile(vals,.025)),
                high=float(np.quantile(vals,.975)),not_worse_than=int(np.sum(eff>=np.array(vals)-1e-8)),draws=len(vals))


def main():
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((a.run/"protocol.json").read_text());rc=json.loads((a.run/"receipt.json").read_text())
    x=pd.read_parquet(a.run/"states.parquet")
    y=pd.read_parquet(a.run/"payoffs.parquet").drop(columns="date")
    d=x.merge(y,on=["entry_id","delay_s"],validate="1:1")
    with threadpool_limits(limits=1):
        pred=predict(d,rc["dates"],cfg)
    pred.to_parquet(a.out/"predictions.parquet",index=False)
    d=d.merge(pred,on=["entry_id","delay_s"],how="left",validate="1:1")
    sel=d[(d.split=="selection")&d.canonical]
    ev=d[(d.split=="evaluation")&d.canonical]
    feb=[i for i in rc["dates"] if "2026-02-01"<=i<"2026-03-01"]
    mar=[i for i in rc["dates"] if i>="2026-03-01"]
    ss,_,_=results(sel,feb,cfg);ee,acts,dat=results(ev,mar,cfg)
    ss.to_csv(a.out/"selection.csv",index=False);ee.to_csv(a.out/"evaluation.csv",index=False)
    classes=dict(chosen=ss,learned=ss[ss.model.str.match(r"^(price|flow)@")],
                 fixed=ss[~ss.model.str.match(r"^(price|flow)@")])
    res={}
    ids,info,active,h,gr,cp,known=dat
    for label,frame in classes.items():
        policy=frame.loc[frame.lcb_score.idxmax(),"model"]
        choice,delta,daily=acts[policy]
        res[label]=dict(policy=policy,evaluation=ee[ee.model==policy].iloc[0].to_dict(),
                        matched_control=control(dat,choice,cfg))
        daily.rename("delta").to_csv(a.out/(label+"_daily.csv"))
        pd.DataFrame(dict(entry_id=ids,date=info.date,side=info.side,decision=choice,
                          delta=delta,known=known)).to_parquet(a.out/(label+"_actions.parquet"),index=False)
    counts=d.groupby(["split","delay_s","active"]).size().rename("n").reset_index()
    counts.to_csv(a.out/"decision_support.csv",index=False)
    # Held-out diagnostics by observed pre-action state, with no selection by future winner.
    sub=ev[(ev.active==1)&ev.close_100.notna()&ev.grace.notna()].copy()
    sub["reclaim_state"]=np.select([sub.current_inside_R>0,sub.current_delta_R>0],[ "above_old_stop","improving_below"],"flat_or_worse_below")
    sub["close_minus_grace"]=sub.close_100-sub.grace
    sub["close_minus_hard"]=sub.close_100-sub.hard
    sub.groupby(["delay_s","reclaim_state"]).agg(n=("entry_id","size"),days=("date","nunique"),
        close_minus_grace=("close_minus_grace","mean"),close_minus_hard=("close_minus_hard","mean"),
        favorable_fraction=("close_minus_grace",lambda x:(x>1e-8).mean())).to_csv(a.out/"state_diagnostics.csv")
    write_json(a.out/"report.json",dict(status="COMPLETE",code_sha256=sha256(Path(__file__)),choices=res,
                                         receipt_sha256=sha256(a.run/"receipt.json")))


if __name__=="__main__":
    main()
