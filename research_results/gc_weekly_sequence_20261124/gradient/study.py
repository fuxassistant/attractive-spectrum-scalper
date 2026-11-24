"""Measure and change auxiliary gradients for the common minute/brick encoder."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"path"))
sys.path.insert(0,str(RUN/"evaluation"))
import online
import evaluate

SETTINGS={"project_side":("side",True,False),"cap_side":("side",False,True),
          "protect_side":("side",True,True),"protect_cash":("cash",True,True)}


def correction(anchor,aux,project,cap):
    a2=torch.dot(anchor,anchor)
    overlap=torch.dot(anchor,aux)
    residual=aux
    if project and overlap<0:
        residual=aux-overlap/a2.clamp_min(1e-16)*anchor
    factor=torch.ones((),device=anchor.device)
    if cap and a2>1e-16:
        factor=(a2.sqrt()/torch.linalg.vector_norm(residual).clamp_min(1e-12)).clamp_max(1.)
    return anchor+factor*residual


def controlled_fit(name,t,ids,folds):
    target,project,cap=SETTINGS[name]
    checks=[]
    def adjust(net,objective,direction,cash):
        params=[p for key,p in net.named_parameters() if key.split(".")[0] in {"minute","brick","static","mix"}]
        primary=direction if target=="side" else cash
        deriv=torch.autograd.grad(primary,params,retain_graph=True)
        objective.backward()
        anchor=torch.cat([g.reshape(-1) for g in deriv])
        total=torch.cat([p.grad.reshape(-1) for p in params])
        aux=total-anchor
        result=correction(anchor,aux,project,cap)
        alignment=torch.dot(anchor,aux)
        after=torch.dot(anchor,result-anchor)
        checks.append((alignment.item(),after.item(),anchor.norm().item(),aux.norm().item()))
        i=0
        for p in params:
            p.grad.copy_(result[i:i+p.numel()].reshape_as(p))
            i+=p.numel()
    online.VARIANTS[name]=dict(bricks=True,penalty=1.5)
    online.run(name,t,ids,folds,folder=HERE/"trained",gradient_transform=adjust)
    out=pd.DataFrame(checks,columns=["before_dot","after_dot","norm_target","norm_aux"])
    if project:
        assert out.after_dot.min()>-1e-5
    out.to_parquet(HERE/"trained"/name/"updates.parquet",index=False)


def summarize():
    ledger=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    rows=[];cash=[];heads=[]
    for name in ["dual_area15",*SETTINGS]:
        folder=RUN/"path" if name=="dual_area15" else HERE
        p=pd.read_parquet(folder/"trained"/name/"predictions.parquet").rename(columns={
            "p_move":"p_reach","score_follow":"ev_follow","score_invert":"ev_invert"})
        d=evaluate.check_prediction(p,ledger,name,False)
        evaluate.evaluate(d,name,cash,heads,by_family=False)
        k=d[d.common & d.y_follow.notna()]
        logloss=-np.log(np.where(k.y_follow.eq(1),k.p_follow,1-k.p_follow).clip(1e-7,1))
        w=pd.Series(logloss,index=k.index).groupby(k.week).mean()
        if name=="dual_area15":ref=w
        delta=ref-w
        lo,hi=evaluate.ci(delta)
        known=d[d.common & d.follow.notna() & d.follow.ne(d.opp)]
        rank=roc_auc_score(known.follow>known.opp,known.ev_follow-known.ev_invert)
        r=dict(model=name,direction_auc=roc_auc_score(k.y_follow,k.p_follow),
               cashside_auc=rank,weekly_ll=w.mean(),gain=delta.mean(),lo=lo/44,hi=hi/44)
        if name in SETTINGS:
            gradients=pd.read_parquet(folder/"trained"/name/"updates.parquet")
            r.update(updates=len(gradients),fraction_conflict=(gradients.before_dot<0).mean(),
                     median_aux_ratio=(gradients.norm_aux/gradients.norm_target.clip(lower=1e-9)).median())
        rows.append(r)
    pd.DataFrame(rows).to_csv(HERE/"comparison.csv",index=False)
    pd.DataFrame(cash).to_parquet(HERE/"economics.parquet",index=False)
    pd.DataFrame(heads).to_parquet(HERE/"heads.parquet",index=False)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for flag1,flag2 in [(False,False),(True,False),(False,True),(True,True)]:
        a=torch.tensor([1.,0.],dtype=torch.float64);b=torch.tensor([-2.,3.],dtype=torch.float64)
        new=correction(a,b,flag1,flag2)-a
        if flag1: assert abs(torch.dot(a,new))<1e-10
        if flag2: assert new.norm()<=a.norm()+1e-10
    t,ids,folds=online.get_data()
    for name in SETTINGS:
        if not (HERE/"trained"/name/"updates.parquet").exists():controlled_fit(name,t,ids,folds)
    summarize()
