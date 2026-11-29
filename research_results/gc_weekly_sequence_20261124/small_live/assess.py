"""Compare actual positions and identical strict labels under the two prospective teachers."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from numba import njit
from labels import HERE,RUN,DATA
sys.path.insert(0,str(RUN/"evaluation"))
from evaluate import auc,ci


def read():
    d=pd.read_parquet(DATA/"meta.parquet",columns=["origin_id","date","session_bucket","priority","signal_ns",
        "fold_id","scale","family","side","exit_ns","entry_ns","mid","entry_mid","x_spread"])
    with np.load(DATA/"arrays.npz") as a:
        assert np.array_equal(a["origin_id"],d.origin_id)
        d["f"]=a["cash_follow"];d["i"]=a["cash_invert"]
        names=json.loads((DATA/"schema.json").read_text())["static_names"]
        d["stretch"]=a["static"][:,names.index("stretch_re")]
        d["full_side"]=a["y_dir"];d["full_hit"]=a["y_reach"]
    l=pd.read_parquet(HERE/"labels.parquet")
    np.testing.assert_array_equal(l.origin_id,d.origin_id)
    d["hit"]=l.live_reach
    d["dir"]=l.live_dir
    d["tie"]=l.hit_at_trigger
    d["gap_fill"]=d.stretch+d.side*(d.entry_mid-d.mid)/d.scale
    d["branch"]=np.select([d.hit.eq(0),d.dir.eq(1),d.dir.eq(0)],[0,1,2],default=-1)
    d["base"]=d.scale.astype(str)+"/"+d.family.str[-1]
    common=pd.read_parquet(DATA/"accounts.parquet",columns=["origin_id","common"])
    d["common"]=d.origin_id.isin(common[common.common].origin_id)
    return d


def geometry(d):
    out=[]
    for cohort,g in [("common",d[d.common]),("all",d[d.fold_id>=0])]:
        for feature in ["stretch","gap_fill"]:
            bins=np.select([g[feature]<-1e-5,g[feature].abs()<=1e-5,g[feature]<=.25,g[feature]<=.75,
                            g[feature]>.75],["negative","zero","0_to_quarter","quarter_to_075","over_075"],default="missing")
            for group,z in g.groupby(bins):
                valid=z.dir.notna()
                out.append(dict(cohort=cohort,feature=feature,bin=group,n=len(z),
                    reach=z.hit.mean(),live_hits=valid.sum(),opposite=z.dir.eq(0).sum(),follow_share=z.dir.mean(),
                    cash_known=z.f.count(),cash_f=z.f.mean(),cash_i=z.i.mean(),ties=z.tie.sum()))
        assert not ((g.gap_fill<=1e-6)&g.dir.eq(0)).any()
    pd.DataFrame(out).to_csv(HERE/"geometry.csv",index=False)


def effective_tables(d):
    """Sequential priors and three branch-payoff pairs. All groups use prior known rows only."""
    n=len(d)
    prior=np.full((n,3),np.nan)
    geometric=np.full((n,3),np.nan)
    payouts=np.full((n,3,2),np.nan)
    f=d.f.to_numpy(dtype=float); i=d.i.to_numpy(dtype=float)
    br=d.branch.to_numpy()
    group=d.groupby(["scale","family","side","session_bucket"]).ngroup().to_numpy()
    mech=d.groupby(["scale","family","side"]).ngroup().to_numpy()
    # Causal threshold bins are in original brick widths, fixed in advance; this is the
    # geometry actually visible at the time of submitting the original market order.
    snapshot=np.searchsorted([1e-5,.25,.75],d.stretch.to_numpy())
    nq=group.max()+1
    simple=mech.max()+1
    by_group=np.zeros((nq,3)); by_extended=np.zeros((nq*4,3)); by_mech=np.zeros((simple,3))
    pay_group=np.zeros((nq,3,2)); pay_count=np.zeros((nq,3))
    pay_mech=np.zeros((simple,3,2)); pay_mech_count=np.zeros((simple,3))
    begin=0
    folds=json.loads((DATA/"folds.json").read_text())
    for fold in folds:
        stop=fold["train_stop"];idx=np.arange(begin,stop);idx=idx[br[idx]>=0]
        np.add.at(by_group,(group[idx],br[idx]),1)
        np.add.at(by_extended,(4*group[idx]+snapshot[idx],br[idx]),1)
        np.add.at(by_mech,(mech[idx],br[idx]),1)
        cash_idx=idx[np.isfinite(f[idx])]
        np.add.at(pay_count,(group[cash_idx],br[cash_idx]),1)
        np.add.at(pay_mech_count,(mech[cash_idx],br[cash_idx]),1)
        amounts=np.column_stack([f[cash_idx],i[cash_idx]])
        np.add.at(pay_group,(group[cash_idx],br[cash_idx]),amounts)
        np.add.at(pay_mech,(mech[cash_idx],br[cash_idx]),amounts)
        current=np.arange(fold["test_start_idx"],fold["test_stop"])
        parent=by_mech[mech[current]]+.5
        parent/=parent.sum(1,keepdims=True)
        counts=by_group[group[current]]+60*parent
        prior[current]=counts/counts.sum(1,keepdims=True)
        extra=by_extended[group[current]*4+snapshot[current]]+60*prior[current]
        geometric[current]=extra/extra.sum(1,keepdims=True)
        overall=pay_mech.sum(0)/np.maximum(1,pay_mech_count.sum(0))[:,None]
        parent_cash=(pay_mech[mech[current]]+10*overall)/(pay_mech_count[mech[current],:,None]+10)
        payouts[current]=(pay_group[group[current]]+60*parent_cash)/(pay_count[group[current],:,None]+60)
        begin=stop
    return prior,geometric,payouts


@njit
def admit(signal,close,action):
    result=np.zeros(len(action),np.bool_)
    free=-1
    for j in range(len(action)):
        if action[j]!=0 and signal[j]>=free:
            result[j]=True
            free=close[j] if close[j]>=0 else signal[j]+901_000_000_000
    return result


def quality(d,mask,source,reach,side,out):
    for head,y,p in [("reach",d.hit,reach),("direction_on_live_hits",d.dir,side),
                      ("side_on_original15h_hits",d.full_side,side)]:
        known=mask&np.isfinite(y)&np.isfinite(p)
        for week,ok in [("all",known),*[(int(k),known&(d.fold_id==k)) for k in range(44)]]:
            yt=y.to_numpy()[ok.to_numpy()];prob=p[ok.to_numpy()].clip(1e-6,1.-1e-6)
            if not len(yt):continue
            out.append(dict(model=source,task=head,week=week,n=len(yt),mean=yt.mean(),p=prob.mean(),
                auc=auc(yt,prob),brier=np.square(yt-prob).mean(),
                loss=-np.where(yt==1,np.log(prob),np.log1p(-prob)).mean(),
                accuracy=((prob>=.5)==yt).mean(),follow_rate=(prob>=.5).mean()))


def economic(d,activity,source,rule,out,weeks):
    activity=np.asarray(activity)
    original=d.common.to_numpy()
    for label,mask in [("fixed",original),("released",admit(d.signal_ns.to_numpy(),d.exit_ns.to_numpy(),activity))]:
        admitted=mask&(activity!=0);known=admitted&d.f.notna().to_numpy()
        money=np.where(activity==1,d.f,d.i)
        cash=money[known]
        w=d.fold_id.to_numpy()
        calendar=np.bincount(w[known],weights=cash,minlength=44)
        expected=np.nan
        if label=="fixed":
            keep=mask&d.f.notna().to_numpy()
            group=d.stratum.to_numpy()[keep]
            count=np.bincount(group)
            af=np.bincount(group,weights=activity[keep]==1)[group]/count[group]
            ai=np.bincount(group,weights=activity[keep]==-1)[group]/count[group]
            expected=(af*d.f.to_numpy()[keep]+ai*d.i.to_numpy()[keep]).sum()
        lo,hi=ci(calendar)
        out.append(dict(source=source,rule=rule,clock=label,origins=mask.sum(),traded=admitted.sum(),known=known.sum(),
            unknown=(admitted&~known).sum(),net=cash.sum(dtype=np.float64),avg=cash.mean() if len(cash) else np.nan,
            matched_random=expected,above_random=cash.sum(dtype=np.float64)-expected,
            lo=lo,hi=hi,positive_weeks=(calendar>1e-6).sum(),minus_best=calendar.sum()-calendar.max()))
        for j,v in enumerate(calendar):
            weeks.append(dict(source=source,rule=rule,clock=label,fold_id=j,net=v))


def main():
    d=read()
    geometry(d)
    history,extra,pay=effective_tables(d)
    d["row"]=np.arange(len(d))
    d=d[d.fold_id>=0].sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    order=d.row.to_numpy();pay=pay[order];history=history[order];extra=extra[order]
    d["stratum"]=d.groupby(["date","base","side","session_bucket"]).ngroup()
    assert np.array_equal(admit(d.signal_ns.to_numpy(),d.exit_ns.to_numpy(),np.ones(len(d),np.int8)),d.common)
    models={}
    for name,k in [("mechanic_session",history),("mechanic_session_stretch",extra)]:
        models[name]=(k[:,1:].sum(1),k[:,1]/k[:,1:].sum(1),None)
    for kind in ["lstm","ssd"]:
        for name,path in [("old_"+kind,RUN/"small_models/trained"/(kind+"_fast")/"predictions.parquet"),
                          ("live_"+kind,HERE/"trained"/kind/"predictions.parquet")]:
            if not path.exists():continue
            p=pd.read_parquet(path).set_index("origin_id",verify_integrity=True).loc[d.origin_id]
            np.testing.assert_array_equal(d.fold_id,p.fold_id)
            models[name]=(p.p_reach.to_numpy(),p.p_follow.to_numpy(),p)
    metrics=[];econ=[];weeks=[]
    for a in [1,-1,0]:
        economic(d,np.full(len(d),a), "control", {1:"FOLLOW",-1:"INVERT",0:"WAIT"}[a],econ,weeks)
    for source,(r,s,network) in models.items():
        print("scoring",source,flush=True)
        quality(d,d.common,source,r,s,metrics)
        weights=np.column_stack([1-r,r*s,r*(1-s)])
        money=(weights[:,:,None]*pay).sum(1)
        pick=np.where(money[:,0]>money[:,1],1,-1)
        side=np.where(s>=.5,1,-1)
        rules={"conditional_side_always":side,"if_reached_follow_else_invert":np.where(r>=.5,1,-1),
               "only_if_reach_both50":np.where(r>=.5,side,0),
               "branch_cash_free":np.where(money.max(1)>0,pick,0),"branch_cash_always":pick}
        if network is not None:
            cash=network[["ev_follow","ev_invert"]].to_numpy()
            rules["network_cash_free"]=np.where(cash.max(1)>0,np.where(cash[:,0]>=cash[:,1],1,-1),0)
        for key,actions in rules.items():economic(d,actions,source,key,econ,weeks)
    pd.DataFrame(metrics).to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(econ).to_csv(HERE/"economics.csv",index=False)
    pd.DataFrame(weeks).to_csv(HERE/"weeks.csv",index=False)


if __name__=="__main__":main()
