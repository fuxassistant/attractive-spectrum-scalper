"""Conditional exit-control diagnostic on document-derived venue clock windows, limited to pre-March support."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from . import clock_admission as A
from . import profit_sequence_model as M
from . import profit_sequence_train as T
from . import profit_sequence_response as R
from .profit_sequence_data import DEST,SOURCE,KEY,STATIC,ORDERS,save_json
from experiments.amplitude_oracle_v1.run import sha256


def design(g,shift,kind):
    c,_=A.clocks(pd.DataFrame({"decision_ns":g.gate_ns}),shift)
    out=g[STATIC].copy()
    for j in [2,3]:
        angle=2*np.pi*j*((g.gate_ns.to_numpy()//10**9)%86400)/86400
        out["utc_sin_"+str(j)]=np.sin(angle)
        out["utc_cos_"+str(j)]=np.cos(angle)
    if kind=="geometry_clock":
        return out
    if kind not in ("add","interact"):
        raise ValueError(kind)
    out=pd.concat([out,c.astype(float)],axis=1)
    if kind=="interact":
        cross={}
        for key in ["width_change","center_shift","relative_position","iterations","target_left_r","live_age"]:
            for k in c:
                cross[k+"__"+key]=c[k].to_numpy()*g[key].to_numpy()
        out=pd.concat([out,pd.DataFrame(cross)],axis=1)
    return out


def run(root):
    calendar_sha=sha256(Path(A.__file__))
    dates=[d for d in json.loads((SOURCE/"protocol.json").read_text())["dates"] if d<"2026-03-01"]
    cols=list(dict.fromkeys(KEY+["gate_ns"]+STATIC))
    g=pd.concat([pd.read_parquet(root/"tapes"/d/"meta.parquet",columns=cols) for d in dates],ignore_index=True)
    raw=M.read_raw(g)
    _,known=M.targets(raw,g.risk.to_numpy())
    ti=ORDERS.index("tight")
    d=raw[:,ti,0]-raw[:,0,0]
    mae=raw[:,ti,1]-raw[:,0,1]
    risk=g.risk.to_numpy()
    y=np.column_stack([d,mae,d<-.25*risk])
    out=root/"development_gate_clocks"
    out.mkdir(exist_ok=True)
    summaries=[]
    panel=[]
    clock,detail=A.clocks(pd.DataFrame({"decision_ns":g.gate_ns}))
    counts=[]
    for name,(before,after,scheduled) in detail.items():
        for moment,idx in [("before",before),("after",after)]:
            active=idx&scheduled
            valid=active&known
            counts.append(dict(marker=name,category=A.SLOTS[name][2],side_of_clock=moment,gate_rows=int(active.sum()),outcome_pairs=int(valid.sum()),
                sessions=g.loc[active,"date"].nunique(),raw_wall_rows=int(idx.sum()),known_net_increment=float(d[valid].sum()),
                mean_increment=float(d[valid].mean()) if valid.any() else np.nan))
    pd.DataFrame(counts).to_csv(out/"clock_support.csv",index=False)
    specs=[("geometry_clock",0),("add",0)]+[("interact",shift) for shift in [-60,-30,0,30,60]]
    with threadpool_limits(1):
        for k,shift in specs:
            f=design(g,shift,k)
            for fold,(a,b) in T.FOLDS.items():
                fit,inner,val=T.split_indices(g,known,a,b,1)
                # Learn normalization on prior eligible sessions; regularization fixed for all shifted clocks.
                x,_=R.make_design(f,fit,"response")
                w=T.session_weights(g.iloc[fit].date.to_numpy())
                z=x[fit]*np.sqrt(w[:,None])
                xx=z.T@z
                lam=.04*len(fit)*np.eye(xx.shape[0])
                lam[0,0]=1e-8
                beta=solve(xx+lam,z.T@(y[fit]*np.sqrt(w[:,None])),assume_a="pos")
                pred=x[val]@beta
                for mode in ["net","guard"]:
                    adv=pred[:,0].copy()
                    if mode=="guard":
                        adv-= .25*np.maximum(0,pred[:,1])+.15*risk[val]*pred[:,2].clip(0,1)
                    choose=np.round(adv,8)>.03
                    v=pd.DataFrame(dict(date=g.iloc[val].date.to_numpy(),delta=np.where(choose,d[val],0.),known=known[val],active=choose))
                    day=v[v.known].groupby("date").agg(delta=("delta","mean"),n=("delta","size"),active=("active","mean")).reset_index()
                    day["fold"]=fold
                    day["model"]=k
                    day["shift"]=shift
                    day["mode"]=mode
                    panel.append(day)
                    summaries.append(dict(model=k,shift=shift,mode=mode,fold=fold,eval_gates=len(val),eval_sessions=len(day),fit_n=len(fit),
                        value_per_gate=day.delta.mean(),protect_fraction=day.active.mean()))
    pd.DataFrame(summaries).to_csv(out/"walkforward.csv",index=False)
    q=pd.concat(panel,ignore_index=True)
    q.to_csv(out/"days.csv",index=False)
    q["spec"]=q.model+q["shift"].astype(str)
    tests=[]
    rng=np.random.default_rng(8844)
    for mode in ["net","guard"]:
        a=q[q["mode"].eq(mode)].pivot(index="date",columns="spec",values="delta")
        for ref in [v for v in a if v!="interact0"]:
            effects=(a.interact0-a[ref]).to_numpy()
            draws=effects[rng.integers(0,len(effects),(4000,len(effects)))].mean(1)
            tests.append(dict(mode=mode,reference=ref,paired_sessions=len(effects),mean=effects.mean(),
                ci025=np.quantile(draws,.025),ci975=np.quantile(draws,.975)))
    pd.DataFrame(tests).to_csv(out/"matched_clocks.csv",index=False)
    if sha256(Path(A.__file__))!=calendar_sha:
        raise RuntimeError("Venue-clock source changed during run")
    save_json(out/"receipt.json",dict(status="COMPLETE",dates=dates,gate_clock_source_sha=calendar_sha,
        state="first live net +0.25R",scope="conditional choice of tight or hard, not entry; pre-March only, clock coverage limited by original 08:15–20:15 UTC opportunities; actual US releases are unknown"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    run(p.parse_args().root)
