"""Small Renko: executable marks and one-position calendars at the proposed signal frequency."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"small_bricks"
sys.path.insert(0,str(HERE.parent/"evaluation"))
import evaluate


@njit(cache=True)
def admit(t,end,act):
    mask=np.zeros(len(t),np.bool_)
    free=-1
    for k in range(len(t)):
        if act[k] and t[k]>=free:
            mask[k]=True
            free=end[k] if end[k]>=0 else t[k]+901*10**9
    return mask


def data():
    fields=["origin_id","signal_ns","exit_ns","date","scale","family","side",
            "session_bucket","x_spread","priority","fold_id"]
    meta=pd.read_parquet(DATA/"meta.parquet",columns=fields)
    arrays=np.load(DATA/"arrays.npz")
    np.testing.assert_array_equal(meta.origin_id,arrays["origin_id"])
    for src,dst in [("cash_follow","follow"),("cash_invert","opp"),("y_break","y_break"),
                    ("y_dir","y_dir"),("y_reach","y_reach")]:
        matrix=arrays[src]
        if matrix.ndim==2 and matrix.shape[1]>1:matrix=matrix[:,1]
        meta[dst]=matrix.reshape(-1)
    risk=np.load(HERE/"risk.npz")
    np.testing.assert_array_equal(risk["origin_id"],meta.origin_id)
    meta["external"]=risk["p"]
    if (HERE/"early_risk.npz").exists():
        early=np.load(HERE/"early_risk.npz")
        np.testing.assert_array_equal(early["origin_id"],meta.origin_id)
        meta["fast"]=early["y"]
        meta["external_fast"]=early["p"]
    meta["base"]="Re"+(100*meta.scale).round().astype(int).astype(str)+"/"+meta.family.astype(str).str[-1]
    expected_priority=meta.base.map({"Re150/3":0,"Re150/2":1,"Re100/3":2,"Re100/2":3,"Re50/3":4,"Re50/2":5})
    np.testing.assert_array_equal(meta.priority,expected_priority)
    folds=json.loads((DATA/"folds.json").read_text())
    d=meta.iloc[folds[0]["test_start_idx"]:].copy()
    d=d.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    assert d.fold_id.nunique()==44
    d["one"]=admit(d.signal_ns.to_numpy(),d.exit_ns.to_numpy(),np.ones(len(d),np.int8))
    return d


def quality(g,cohort,variant,metrics):
    break_target="fast" if "fast" in variant else "y_break"
    external="external_fast" if "fast" in variant else "external"
    for pred,true in [("p_reach","y_reach"),("p_break",break_target),("p_follow","y_dir"),(external,break_target)]:
        h=g[g[true].notna()&g[pred].notna()]
        for part,z in [("overall",h),*h.groupby("fold_id")]:
            target=z[true].to_numpy();prob=z[pred].to_numpy().clip(1e-7,1-1e-7)
            if len(z)==0:continue
            metrics.append(dict(model=variant,cohort=cohort,head=pred,fold=part,known=len(z),prevalence=target.mean(),
                auc=evaluate.auc(target,prob),ll=-np.log(np.where(target>0,prob,1-prob)).mean(),
                brier=np.square(target-prob).mean()))


def evaluate_account(g,choice,model,rule,clock,cohort,results):
    g=g.copy()
    engaged=choice!=0
    if clock=="released":
        taken=admit(g.signal_ns.to_numpy(),g.exit_ns.to_numpy(),engaged)
        choice=np.where(taken,choice,0)
    g["act"]=choice
    observed=g.dropna(subset=["follow","opp"]).copy()
    k=observed[observed.act.ne(0)].copy()
    f=k.follow.to_numpy(dtype=np.float64)
    i=k.opp.to_numpy(dtype=np.float64)
    k["net"]=np.where(k.act.gt(0),f,i)
    k["move"]=k.act.to_numpy()*(f-i)/2.
    k["cost"]=-(f+i)/2.
    np.testing.assert_allclose(k.net,k.move-k.cost,atol=1e-5)
    week=k.groupby("fold_id").net.sum().reindex(range(44),fill_value=0)
    lo,hi=evaluate.ci(week)
    cash=k.net.to_numpy()
    null=np.nan
    if clock=="reserved" and len(observed):
        observed["f"]=observed.act.eq(1)
        observed["i"]=observed.act.eq(-1)
        groups=observed.groupby(["date","session_bucket","base","side"],dropna=False)
        null=(groups.f.transform("mean")*observed.follow+groups.i.transform("mean")*observed.opp).sum()
    results.append(dict(model=model,rule=rule,cohort=cohort,clock=clock,
        slots=len(g),requested=engaged.sum(),admitted=np.count_nonzero(choice),known=len(k),unknown=np.count_nonzero(choice)-len(k),
        gross_move=k.move.sum(),spread=k.cost.sum(),oracle_same_fills=np.maximum(f,i).sum(),
        net=cash.sum(),mean=cash.mean() if len(k) else np.nan,
        wins=cash[cash>0].sum(),losses=-cash[cash<0].sum(),null_same_sides=null,
        required_weighted_accuracy=.5*(1+k.cost.sum()/k.move.abs().sum()) if k.move.abs().sum()>0 else np.nan,
        dd=evaluate.max_dd(cash),ex_best=week.sum()-week.max(),positive_weeks=week.gt(0).sum(),
        active_weeks=k.fold_id.nunique(),lo=lo,hi=hi))
    return week.to_frame("net").reset_index().assign(model=model,rule=rule,cohort=cohort,clock=clock)


def main():
    d=data()
    metrics=[];results=[];weeks=[]
    names=["mechanical",*[p.parent.name for p in sorted((HERE/"trained").glob("*/fits.csv"))]]
    for name in names:
        g=d.copy()
        if name!="mechanical":
            fn=HERE/"trained"/name/"predictions.parquet"
            if not fn.exists():continue
            p=pd.read_parquet(fn)
            assert len(p)==len(g) and p.origin_id.is_unique
            g=g.merge(p.drop(columns="fold_id"),on="origin_id",validate="one_to_one")
        cohorts=[("common",g[g.one],g),*((label,z,z) for label,z in g.groupby("base"))]
        for label,reserved,released in cohorts:
            if name!="mechanical":quality(reserved,label,name,metrics)
            for clock,sub in [("reserved",reserved),("released",released)]:
                ones=np.ones(len(sub),np.int8)
                if name=="mechanical":rules={"follow":ones,"invert":-ones}
                else:
                    side=np.where(sub.p_follow>=.5,1,-1)
                    rules={"side50":side,"confidence55":np.select([sub.p_follow>=.55,sub.p_follow<=.45],[1,-1],0),
                           "spread_quarter":np.where(sub.x_spread<=sub.scale/4,side,0),
                           "money":np.where(np.maximum(sub.ev_follow,sub.ev_invert)>0,np.where(sub.ev_follow>=sub.ev_invert,1,-1),0)}
                for rule,action in rules.items():
                    weeks.append(evaluate_account(sub,action,name,rule,clock,label,results))
    pd.DataFrame(metrics).to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(results).to_csv(HERE/"performance.csv",index=False)
    pd.concat(weeks,ignore_index=True).to_parquet(HERE/"weekly.parquet",index=False)


if __name__=="__main__":main()
