"""Choose how often to tighten at the first real profit, subject to explicit cash and foregone-winner budgets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from . import profit_search as market
from .build import sha256, write_json

NET_BUDGETS=(0.,.02,.05)
WINNER_BUDGETS=(.02,.05,.10,.25)
KEY=["date","origin_ns","gate_ns","side","scale_s","target_frac"]
STATE=["target_left_r","live_age","live_adverse_r","relative_position","risk"]


def corpus(study,dates,labels):
    cols=KEY+STATE+[f"{m}_{arm}" for m in ("net","dd","mae") for arm in market.ARMS if labels]
    z=pd.concat([pd.read_parquet(study/"days"/(d+".parquet"),columns=cols) for d in dates],ignore_index=True)
    z=z[z.gate_ns.ge(0)&z.scale_s.eq(360)&z.target_frac.eq(.85)&z.relative_position.le(.5)&~(z.relative_position.eq(.5)&z.side.eq(-1))].reset_index(drop=True)
    z["phase"]=((z.origin_ns//10**9-(8*3600+15*60))//120)%6
    z["cell"]=np.searchsorted([.75,1.5],z.target_left_r,side="right")*4+2*z.live_age.ge(15)+z.live_adverse_r.ge(.5)
    return z


def solve(z,net_slack,winner_slack,cellular):
    a,dd,mae=market.arrays(z);good=np.isfinite(a).all(1)&np.isfinite(dd).all(1)&np.isfinite(mae).all(1)
    z=z[good];a,dd=a[good],dd[good];n,k=a.shape;c=z.cell.to_numpy().astype(int) if cellular else np.zeros(n,int);nc=12 if cellular else 1
    net=a-a[:,:1];saved=dd[:,:1]-dd
    # Dollars of profitable HARD outcomes clipped by the new exit; other winners cannot offset that debit.
    clipped=np.where(a[:,:1]>0,np.maximum(a[:,:1]-a,0.),0.)
    months=z.date.str.slice(0,7).to_numpy()
    def total(mtx,ix):
        out=np.zeros((nc,k));np.add.at(out,c[ix],mtx[ix]);return out.ravel()
    all_=np.ones(n,bool);obj=-total(saved,all_)/n
    lhs=[];rhs=[]
    for month in np.unique(months):
        ix=months==month
        lhs.extend([-total(net,ix)/ix.sum(),total(clipped,ix)/ix.sum()])
        rhs.extend([net_slack,winner_slack*np.maximum(a[ix,0],0.).mean()])
    eq=np.kron(np.eye(nc),np.ones((1,k)))
    counts=np.bincount(c,minlength=nc)
    bounds=[(0.,1.) if j==0 or counts[h]>=60 else (0.,0.) for h in range(nc) for j in range(k)]
    result=linprog(obj,A_ub=np.array(lhs),b_ub=np.array(rhs),A_eq=eq,b_eq=np.ones(nc),bounds=bounds,method="highs")
    if not result.success:raise ValueError("Hard is always a feasible solution: "+result.message)
    w=np.maximum(0.,result.x.reshape(nc,k));w/=w.sum(1)[:,None]
    if not np.allclose(w.sum(1),1.,atol=1e-8) or np.any(np.array(lhs)@w.ravel()-rhs>2e-6):raise ValueError("Training constraints violated")
    return w


def uniform(z):
    return np.array([int.from_bytes(hashlib.sha256(f"{t}/{s}/rm414".encode()).digest()[:8],"little")/2**64 for t,s in zip(z.origin_ns,z.side)])


def chosen(w,z,u):
    prob=w[z.cell.to_numpy().astype(int)] if len(w)>1 else np.broadcast_to(w,(len(z),w.shape[1]))
    draw=np.minimum((u[:,None]>=np.cumsum(prob,1)).sum(1),w.shape[1]-1)
    return prob,draw


def summary(z,prob,draw):
    a,dd,mae=market.arrays(z);ok=np.isfinite(np.stack([a,dd,mae])).all((0,2))
    z=z[ok].reset_index(drop=True);a,dd,mae,prob,draw=a[ok],dd[ok],mae[ok],prob[ok],draw[ok]
    net=a-a[:,:1];saving=dd[:,:1]-dd;clipped=np.where(a[:,:1]>0,np.maximum(a[:,:1]-a,0.),0.)
    ix=np.arange(len(a));ph=z.phase
    def grouped(v):return pd.Series(v).groupby(z.date).sum().to_numpy()/6
    ref=grouped(a[:,0]);random=np.random.default_rng(119).integers(0,len(ref),(5000,len(ref)))
    res=[]
    for name,p in [("expected",prob),("sealed_draw",np.eye(len(market.ARMS))[draw])]:
        n=(p*net).sum(1);s=(p*saving).sum(1);c=(p*clipped).sum(1)
        daily=grouped(n);ci=np.quantile(daily[random].sum(1),[.025,.975]);sv=grouped(s)
        res.append(dict(mode=name,gates=len(ok),complete=len(a),changed_fraction=float((1-p[:,0]).mean()),
            delta_per_gate=n.mean(),account_delta=daily.sum(),low=ci[0],high=ci[1],saved_giveback_per_gate=s.mean(),
            winner_dollars_clipped_fraction=c.sum()/np.maximum(a[:,0],0.).sum(),delta_mae=np.mean((p*(mae-mae[:,:1])).sum(1)),
            positive_dates=int((daily>1e-6).sum()),phase_delta_min=pd.Series(n).groupby(ph).sum().min(),phase_delta_max=pd.Series(n).groupby(ph).sum().max()))
    return res


def run(study,out):
    dates=sorted(p.stem for p in (study/"days").glob("*.parquet"));pre=[d for d in dates if d<"2026-03-01"];post=[d for d in dates if d>="2026-03-01"]
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"protocol.json",dict(source=sha256(Path(__file__)),data=sha256(study/"protocol.json"),net_slack=NET_BUDGETS,
        permitted_winner_clipping=WINNER_BUDGETS,min_support=60,
        condition="first reachable +.25R; one prechosen near retest at 360s and target .85W; six phase accounts",
        objective="maximize avoided realized giveback, each historical calendar month simultaneously constrains net cash deterioration per gate and fraction of baseline winner dollars sacrificed",
        scope="additional risk diagnosis on previously examined market. Empirical training budgets are not out-of-sample guarantees. Conditional gates alone cannot establish net strategy profit."))
    train=corpus(study,pre,True);valid=[];weights={}
    for l in NET_BUDGETS:
        for w in WINNER_BUDGETS:
            for separate in [False,True]:
                tag=f"{'state' if separate else 'global'}_{l:.2f}_{w:.2f}"
                for lo,hi in market.FOLDS:
                    tr=train[train.date.lt(lo)];v=train[train.date.ge(lo)&train.date.lt(hi)].reset_index(drop=True)
                    p=solve(tr,l,w,separate);pv,d=chosen(p,v,uniform(v))
                    valid.extend([dict(role=tag,fold=lo,**r) for r in summary(v,pv,d)])
                weights[tag]=solve(train,l,w,separate).tolist()
    pd.DataFrame(valid).to_csv(out/"forward_budget_checks.csv",index=False)
    weights["hard"]=[[1.,0,0,0,0,0,0]]
    weights["tight"]=[[0,0,1.,0,0,0,0]]
    write_json(out/"frozen.json",dict(weights=weights,validation=sha256(out/"forward_budget_checks.csv")))
    x=corpus(study,post,False);u=uniform(x);lock=x[KEY+["cell","phase"]].copy()
    for tag,v in weights.items():lock[tag]=chosen(np.array(v),x,u)[1]
    lock.to_parquet(out/"sealed_actions.parquet",index=False)
    write_json(out/"seal.json",dict(choices=sha256(out/"sealed_actions.parquet"),weights=sha256(out/"frozen.json"),xfields=KEY+STATE))
    test=corpus(study,post,True);sealed=pd.read_parquet(out/"sealed_actions.parquet")
    pd.testing.assert_frame_equal(sealed[KEY],test[KEY])
    final=[]
    for tag,v in weights.items():
        prob,draw=chosen(np.array(v),test,u)
        if not np.array_equal(draw,sealed[tag]):raise ValueError("Sealed participation changed")
        final.extend([dict(role=tag,**r) for r in summary(test,prob,draw)])
    pd.DataFrame(final).to_csv(out/"risk_cash_frontier.csv",index=False)
    write_json(out/"receipt.json",dict(seal=sha256(out/"seal.json"),table=sha256(out/"risk_cash_frontier.csv"),dates=len(post),
        note="only after first positive gate. Both realized assignments and mathematical means of the frozen mixtures are included."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.study,a.out)
