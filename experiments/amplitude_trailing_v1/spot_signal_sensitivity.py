"""Planted cash targets on real observed pre-2023 XAUUSD signal menus."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .build import sha256,write_json
from .spot_learn import sample_slots
from .spot_signal_learn import data,fit_train,matrix,select

FEE=.50
EDGES=(None,.10,.30,.75)
SEEDS=(4171,7203)


def planted(x):
    return ((x.confirmation>0)&(x.target_w>=.80)&(x.close_from_trigger>=.15)&
            ((x.low_visits+x.high_visits)>=1)).to_numpy()


def signs(minute,seed):
    u=np.asarray(minute,dtype=np.uint64)+np.uint64(0x9e3779b97f4a7c15)+np.uint64(seed)*np.uint64(977)
    u=(u^(u>>30))*np.uint64(0xbf58476d1ce4e5b9)
    u=(u^(u>>27))*np.uint64(0x94d049bb133111eb)
    return np.where(((u^(u>>31))&1)!=0,1.,-1.)


def info(src,cache,year,divisor):
    dst=cache/f"{year}.npz"
    if dst.exists():return
    slots,x,y,i=data(src,year);bad=np.bincount(i,weights=(y.status!=1),minlength=len(slots))>0
    keep=sample_slots(slots.minute,divisor)[i]&~bad[i]
    z=x[keep]
    np.savez_compressed(dst,minute=z.minute.to_numpy(),treated=planted(z),risk=np.maximum(.20,.25*z.width.to_numpy()),
                        gross=y[keep].gross.to_numpy(),action=z.action.to_numpy())


def training(cache,aux,year):
    by={k:[] for k in ("X","w","mae","minute","treated","risk","gross")}
    for yr in range(year-5,year):
        with np.load(cache/f"{yr}.npz",allow_pickle=False) as original,np.load(aux/f"{yr}.npz",allow_pickle=False) as f:
            if not np.array_equal(f["action"],original["action"]) or not np.allclose(f["gross"]-.50,original["cash"]):
                raise ValueError("Planted-control training organizer changed")
            by["X"].append(original["X"]);by["w"].append(original["w"]);by["mae"].append(original["Y"][:,1])
            for k in ("minute","treated","risk","gross"):by[k].append(f[k])
    return {k:np.concatenate(v) for k,v in by.items()}


def synth(gross,sign,indicator,edge):
    # This target is an artificial terminal payment, not an OHLC path or a prediction of market returns.
    addition=0 if edge is None else (FEE+edge)*indicator
    return sign*gross+addition


def metrics(slots,ids,good,treated,gross,edge,rows):
    active=slots.gate.to_numpy()>0
    scope=active&good
    offered=np.bincount(ids,weights=treated,minlength=len(slots))>0
    potential=(float(edge)*int((scope&offered).sum())) if edge is not None else 0.
    q=(rows>=0)&scope;indices=rows[q];treat=treated[indices] if edge is not None else np.zeros(len(indices),bool)
    expected=np.where(treat,0. if edge is None else edge,-FEE)
    return dict(all_slots=len(slots),signaled=int(active.sum()),common_known=int(scope.sum()),
                treated_menu=int((scope&offered).sum()),proposed=int(q.sum()),true_treated=int(treat.sum()),
                false_positive=int((~treat).sum()),expected_cash=float(expected.sum()),
                realized_cash=float((gross[indices]-FEE).sum(dtype=np.float64)),oracle_expected=potential)


def main():
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("original",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True);aux=out/"aux";aux.mkdir(exist_ok=True)
    cfg=json.loads((a.source/"protocol.json").read_text())["cfg"]
    protocol=dict(version="post_signal_cash_sensitivity_v1",source=sha256(a.source/"complete.json"),seeds=SEEDS,edges=EDGES,
      cutoff="confirmation>0 AND target distance >=0.80 zone width AND close reclaim>=0.15 zone width AND at least one prior wall visit",
      setup="Only pre-2023 raw outcomes. Independent deterministic random sign per signal origin and seed multiplies each real gross mark, shared by competing arms. This cancels any predictable expected signed return over repeated randomizations without changing payoff magnitudes, availability or clustered arm covariance. On the planted observable subset add 0.50 plus the specified edge USD/oz at terminal. For None, no action receives any payment.",
      expectation="Theoretical cash is +edge on qualifying arms, -0.50 elsewhere, zero for WAIT. No numerical oracle over observed outcome noise. Report expected and realized cash on all complete live menus, and the share of the planted attainable expectation recovered. A terminal premium is an artificial learning/control experiment.",
      models="Two original prefix learners (ridge and tree) at the same zero-cash gate; a two-group expert flag estimates each group's mean payoff in the preceding 5 years. Without future labels the flag simply expresses the planted condition. Auxiliary target is an independent historical path-risk covariate and a synthetic sign class, not an assertion of a physically consistent price path.",
      code=sha256(Path(__file__)))
    if (out/"protocol.json").exists() and json.loads((out/"protocol.json").read_text())!=json.loads(json.dumps(protocol)):
        raise ValueError("Changed sensitivity configuration")
    write_json(out/"protocol.json",protocol)
    for yr in range(2013,2023):info(a.source,aux,yr,cfg["fit_divisor"])
    rows=[]
    for year in range(2018,2023):
        dest=out/f"{year}.csv"
        if dest.exists():rows.extend(pd.read_csv(dest).to_dict("records"));continue
        tr=training(a.original/"cache",aux,year);slots,x,y,ids=data(a.source,year)
        X=matrix(x);risk=np.maximum(.2,.25*x.width.to_numpy());test_t=planted(x)
        good=np.bincount(ids,weights=(y.status!=1),minlength=len(slots))==0
        yearrows=[]
        for seed in SEEDS:
            noise=signs(tr["minute"],seed);testnoise=signs(x.minute,seed)
            for edge in EDGES:
                gross=synth(tr["gross"],noise,tr["treated"],edge)
                tr["Y"]=np.column_stack([(gross/tr["risk"]).clip(-10,10),tr["mae"],gross>FEE]).astype("f4")
                actual=synth(y.gross.to_numpy(),testnoise,test_t,edge)
                for family in ("expert_flag","ridge_full","tree_full"):
                    if family=="expert_flag":
                        values_=[np.average(gross[tr["treated"]==k],weights=tr["w"][tr["treated"]==k]) for k in (False,True)]
                        # Identical expected rewards within the expert group; tie order is the fixed original menu.
                        pred=np.asarray(values_)[test_t.astype(int)]-FEE
                    else:
                        model,cols,scale,mu,sd=fit_train(tr,family,cfg);test=X[:,cols]
                        if scale is not None:test=scale.transform(test)
                        with threadpool_limits(limits=1):value=model.predict(test)*sd+mu
                        pred=value[:,0]*risk-FEE
                    a0=select(len(slots),ids,pred,0.)
                    yearrows.append(dict(year=year,seed=seed,edge="null" if edge is None else str(edge),model=family,
                               **metrics(slots,ids,good,test_t,actual,edge,a0)))
        pd.DataFrame(yearrows).to_csv(dest,index=False);rows.extend(yearrows);print("Planted signal",year,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/"results.csv",index=False)
    s=df.groupby(["edge","model","seed"],dropna=False)[["common_known","proposed","true_treated","false_positive","expected_cash","realized_cash","oracle_expected"]].sum().reset_index()
    s["capture_fraction"]=s.expected_cash/s.oracle_expected.where(s.oracle_expected>0)
    s.to_csv(out/"by_seed.csv",index=False)
    write_json(out/"complete.json",dict(status="PRE_2023_SYNTHETIC_SENSITIVITY",rows=len(df),protocol=sha256(out/"protocol.json")))


if __name__=="__main__":main()
