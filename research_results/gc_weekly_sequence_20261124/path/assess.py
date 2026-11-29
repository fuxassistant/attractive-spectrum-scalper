"""Blind-week scores and realized common-slot economics across different gradient targets."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
import evaluate
import ledger


def predictions():
    for file in sorted((HERE/"trained").glob("*/predictions.parquet")):
        p=pd.read_parquet(file).rename(columns={"p_move":"p_reach","score_follow":"ev_follow","score_invert":"ev_invert"})
        if p.path_follow.notna().all():
            # Both target families express a centered, bounded score, approximately USD per oz.
            # Decision consults a positive monetary score and an independently positive
            # predicted area on that side; magnitude preserves uncertainty.
            sf=p.ev_follow.where(p.path_follow.gt(0),-np.inf)
            si=p.ev_invert.where(p.path_invert.gt(0),-np.inf)
            p["action"]=np.where(np.maximum(sf,si)>0,np.where(sf>=si,1,-1),0)
        yield file.parent.name,p


def aligned_report(z,pred):
    basis=z.merge(pd.read_parquet(RUN/"contact/actions.parquet",columns=[
        "origin_id","aligned_exit_ns","aligned_follow","aligned_invert"]),on="origin_id",validate="one_to_one")
    known_clock=basis.exit_ns.ge(0)&basis.aligned_exit_ns.ge(0)
    basis["reserve_ns"]=np.where(known_clock,np.maximum(basis.exit_ns,basis.aligned_exit_ns),
                                basis.signal_ns+901*10**9)
    basis=basis.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    paired=ledger.fixed_queue(basis.assign(exit_ns=basis.reserve_ns))
    group=basis.loc[paired].copy()
    oracle=np.where(group.y_follow.notna(),np.where(group.y_follow.ge(.5),1,-1),0)
    records=[]
    def calculate(g,policies):
        out=[]
        for name,act in policies.items():
            # Full observed mechanical+boundary results, to compare solely exit timing.
            q=g[g.follow.notna() & g.aligned_follow.notna()].copy()
            action=pd.Series(act,index=g.index).loc[q.index]
            q["active"]=action!=0
            q["before"]=np.where(action>0,q.follow,np.where(action<0,q.opp,0))
            q["aligned"]=np.where(action>0,q.aligned_follow,np.where(action<0,q.aligned_invert,0))
            q["f"]=action>0
            q["i"]=action<0
            strata=q.groupby(["date","base","session_bucket","side"])
            q["null"]=strata.f.transform("mean")*q.aligned_follow+strata.i.transform("mean")*q.aligned_invert
            weekly=q.groupby("week").agg(before=("before","sum"),aligned=("aligned","sum"),null=("null","sum"))
            for clock in ["before","aligned"]:
                lo,hi=evaluate.ci(weekly[clock])
                out.append(dict(policy=name,clock=clock,slots=len(g),known=len(q),
                    active_known=q.active.sum(),net=q[clock].sum(),positive_weeks=weekly[clock].gt(0).sum(),
                    lo=lo,hi=hi,without_best=weekly[clock].sum()-weekly[clock].max(),
                    matched_aligned_null=q.null.sum(),mean_on_known_active=q[clock].sum()/max(1,q.active.sum())))
        return out
    records+=calculate(group,{"follow":np.ones(len(group)),"invert":-np.ones(len(group)),
                              "future_hit_side_else_wait_DIAGNOSTIC":oracle})
    for name,p in pred:
        g=group.merge(p,on="origin_id",validate="one_to_one")
        policies={name+":side50":np.where(g.p_follow>=.5,1,-1),
                  name+":conf55":np.select([g.p_follow>=.55,g.p_follow<=.45],[1,-1],0)}
        records+=calculate(g,policies)
    pd.DataFrame(records).to_csv(HERE/"aligned_exits.csv",index=False)


def main():
    z=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    teachers,economics,area_scores=[],[],[]
    paths=pd.read_parquet(HERE/"areas.parquet")
    pred=list(predictions())
    if not pred: raise RuntimeError("no complete forecasts")
    for name,p in pred:
        g=evaluate.check_prediction(p,z,name,False)
        evaluate.evaluate(g,name,economics,teachers,by_family=False)
        observed=z[z.common].merge(p,on="origin_id",validate="one_to_one").merge(paths,on="origin_id")
        rate=2. if name=="dual_area20" else 1.5
        diff=observed.follow_gain_base-rate*observed.follow_loss_base-observed.invert_gain_base+rate*observed.invert_loss_base
        cash=observed.follow-observed.opp
        for label,value in [("cash",cash),("path",diff),("first",observed.y_follow-.5)]:
            for head,score in [("first",observed.p_follow),("cash",observed.ev_follow-observed.ev_invert),
                               ("path",observed.path_follow-observed.path_invert)]:
                mask=value.notna()&value.ne(0)&score.notna()
                if not mask.any():continue
                y=value[mask].gt(0)
                area_scores.append(dict(variant=name,target=label,score=head,known=mask.sum(),
                    auc=roc_auc_score(y,score[mask])))
    pd.DataFrame(teachers).to_parquet(HERE/"metrics.parquet",index=False)
    pd.DataFrame(economics).to_parquet(HERE/"economics.parquet",index=False)
    pd.DataFrame(area_scores).to_csv(HERE/"gradient_comparison.csv",index=False)
    aligned_report(z,pred)
    print("complete variants",len(pred),flush=True)


if __name__=="__main__": main()
