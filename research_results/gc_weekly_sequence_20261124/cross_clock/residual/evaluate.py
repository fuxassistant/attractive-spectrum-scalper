"""Out-of-time directional, paired-null and equal-opportunity after-spread results."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


HERE=Path(__file__).resolve().parent
NS=10**9
EPS=1.e-8


def block_weights():
    rnd=np.random.default_rng(240991)
    week=(rnd.integers(44,size=(4000,11))[:,:,None]+np.arange(4))%44
    return np.stack([(week==k).sum((1,2)) for k in range(44)],1)


def interval(x,weights):
    return np.quantile(weights@x,[.025,.975])


def areas(y,s,w,wboot):
    active=np.isfinite(y)&np.isfinite(s)
    y,s,w=y[active],s[active],w[active]
    if not len(y) or len(np.unique(y))<2:return [len(y),np.nan,np.nan,np.nan,np.nan]
    m=np.zeros(44);den=np.zeros(44)
    for n in range(44):
        subset=w==n
        if np.unique(y[subset]).size==2:
            den[n]=subset.sum()
            m[n]=roc_auc_score(y[subset],s[subset])*den[n]
    with np.errstate(invalid="ignore"):
        distribution=(wboot@m)/(wboot@den)
    low,high=np.nanquantile(distribution,[.025,.975])
    return [len(y),roc_auc_score(y,s),m.sum()/den.sum(),low,high]


def oriented_label(v):
    return np.where(np.isfinite(v)&(np.abs(v)>EPS),(v>0).astype(float),np.nan)


def geometry_gate(d):
    strength=np.abs(d.geometry.to_numpy()-.5)
    ids=d.fold_id.to_numpy()
    admitted=np.zeros(len(d),bool)
    for f in range(44):
        prev=(ids<f)&(ids>=max(-1,f-4))
        cutoff=np.quantile(strength[prev],.8)
        admitted[ids==f]=strength[ids==f]>=cutoff
    return admitted


def economics(d,p,use,side,scenario,keep,wboot):
    # This test concerns a fixed set of non-overlapping real slots. Rejected offers occupy their original slots.
    mask=keep & use
    on=mask & d.real_drift.notna().to_numpy(); pair=on & d.paired.to_numpy()
    used=d.loc[on,["origin_id","fold_id","date","scale","confirmation","session_bucket","real_follow","real_opp",
                   "real_drift","real_cost","midnull","residual"]].copy()
    used["dir"]=side[on]
    used["cash"]=np.where(used.dir>0,used.real_follow,used.real_opp)
    used["gross"]=used.dir*used.real_drift
    used["geom"]=used.dir*used.midnull
    used["excess"]=used.dir*used.residual
    f=used.groupby(["fold_id","scale","confirmation","session_bucket"],sort=False).dir.transform("mean")
    used["matched"]=(f*used.real_drift-used.real_cost)
    np.testing.assert_allclose(used.cash,used.gross-used.real_cost,atol=1.e-10)
    wp=used.groupby("fold_id")[["cash","gross","real_cost","matched","geom","excess"]].sum().reindex(range(44),fill_value=0)
    net=wp.cash.to_numpy();delta=net-wp.matched.to_numpy()
    mix_low,mix_high=interval(delta,wboot)
    lo,hi=interval(net,wboot)
    return dict(scenario=scenario,offered=len(d),asked=int(mask.sum()),known=int(on.sum()),unknown=int(mask.sum()-on.sum()),
        paired=int(pair.sum()),follow_share=used.dir.gt(0).mean(),gross=used.gross.sum(),spread=used.real_cost.sum(),net=net.sum(),
        net_lo=lo,net_hi=hi,always_follow_same=used.real_follow.sum(),always_invert_same=used.real_opp.sum(),
        permuted_same_share=used.matched.sum(),excess_over_random=delta.sum(),excess_lo=mix_low,excess_hi=mix_high,
        net_without_best=net.sum()-net.max(),positive_weeks=(net>EPS).sum(),pair_geometry=used.geom.sum(),
        pair_residual=used.excess.sum(),paired_gross=used.loc[used.midnull.notna(),"gross"].sum()),wp


def main():
    all_rows=pd.read_parquet(HERE/"rows.parquet")
    all_rows["geom_gate"]=geometry_gate(all_rows)
    d=all_rows[all_rows.fold_id.ge(0)].copy().reset_index(drop=True)
    assert d.origin_id.is_unique and len(d)==14801
    ix=d.origin_id.to_numpy()
    f=d.fold_id.to_numpy();rp=d.real_drift.to_numpy();r=d.residual.to_numpy();n=d.midnull.to_numpy()
    real=oriented_label(rp);res=oriented_label(r);mid=oriented_label(n);material=d.material.to_numpy()
    hitdir=np.where(material==1,real,np.nan)
    outcomes={"residual_side":res,"residual_side_on_real_material":np.where(material==1,res,np.nan),
        "real_side":real,"real_side_material":hitdir,"paired_midnull_side":mid,"real_either_dollar":material}
    wboot=block_weights()
    records=[];money=[];week_rows=[];directions=[];switches=[];quantiles=[]
    predicted=[]
    for p in sorted(HERE.glob("*_*/predictions.parquet")):
        z=pd.read_parquet(p)
        predicted.append(z)
    if not predicted:raise RuntimeError("No completed predictions")
    preds=pd.concat(predicted,ignore_index=True)
    # An ensemble is reported only when BOTH predeclared seeds have completed for every row.
    if len(preds)==8*len(d):
        ens=preds.groupby(["origin_id","fold_id","arch","target"],sort=False).agg(
            p_side=("p_side","mean"),gross_est=("gross_est","mean"),p_material=("p_material","mean"),
            ask_side=("ask_side","mean"),ask_money=("ask_money","mean")).reset_index()
        ens["ask_side"]=ens.ask_side.eq(1)
        ens["ask_money"]=ens.ask_money.eq(1)
        ens["seed"]=-1
        preds=pd.concat([preds,ens],ignore_index=True)
    compare_side={}
    wp_all={}
    always=np.ones(len(d),bool);common=d.geom_gate.to_numpy()
    scopes={"all":always,"paired":d.paired.to_numpy()}
    for (arch,seed,target),z in preds.groupby(["arch","seed","target"],sort=True):
        q=z.set_index("origin_id",verify_integrity=True).loc[ix]
        assert np.isfinite(q[["p_side","gross_est","p_material"]].to_numpy()).all()
        key=(arch,seed,target)
        p=q.p_side.to_numpy();cash=q.gross_est.to_numpy();ev=q.p_material.to_numpy()
        for score_name,sc in [("classifier",p),("money",cash),("material",ev)]:
            metrics={"real_either_dollar":material} if score_name=="material" else {k:y for k,y in outcomes.items() if k!="real_either_dollar"}
            for name,y in metrics.items():
                count,auc,within,lo,hi=areas(y,sc,f,wboot)
                records.append(dict(arch=arch,seed=seed,target=target,score=score_name,observed=name,n=count,
                                    auc=auc,within_week=within,within_lo=lo,within_hi=hi))
        for head,side,own in [("classifier",np.where(p>=.5,1,-1),q.ask_side.to_numpy(bool)),
                              ("money",np.where(cash>=0,1,-1),q.ask_money.to_numpy(bool))]:
            compare_side[(arch,seed,target,head)]=side
            for tag,active in [("mandatory",always),("same_geometry_gate",common),("own_prior_q80",own)]:
                for universe,scope in scopes.items():
                    row,weeks=economics(d,None,active,side,tag,scope,wboot)
                    money.append(dict(arch=arch,seed=seed,target=target,head=head,scope=universe,**row))
                    wp_all[(arch,seed,target,head,tag,universe)]=weeks
                    if universe=="all":
                        week_rows.extend(weeks.reset_index().assign(arch=arch,seed=seed,target=target,head=head,scenario=tag).to_dict("records"))
            if seed==-1:
                ranks=pd.qcut(pd.Series(p if head=="classifier" else cash).rank(method="first"),10,labels=False)
                report=pd.DataFrame(dict(bin=ranks,real=real,residual=res,midnull=mid,real_drift=rp,
                                        residual_dollars=r,geometry_dollars=n)).groupby("bin").mean().reset_index()
                quantiles.extend(report.assign(arch=arch,target=target,head=head).to_dict("records"))
    for (arch,seed,target,head),bb in compare_side.items():
        if target!="residual":continue
        aa=compare_side[(arch,seed,"raw",head)]
        for scope,subset in [("all",always),("coarse_aligned",d["align"].eq(1).to_numpy()),
                             ("coarse_opposite",d["align"].eq(-1).to_numpy()),("coarse_unformed",d["align"].eq(0).to_numpy()),
                             ("common_geometry_gate",common)]:
            ok=(aa!=bb)&subset&np.isfinite(rp)
            known_d=np.where(ok,(bb-aa)*rp,0.)
            # np.where(..., NaN, 0) retains NaN only for pair-censored rows selected by the wrong mask.
            usable=ok & np.isfinite(r)
            paired_excess=np.where(usable,(bb-aa)*r,0.);paired_geom=np.where(usable,(bb-aa)*n,0.)
            weekly=np.bincount(f,weights=known_d,minlength=44)
            lo,hi=interval(weekly,wboot)
            switches.append(dict(arch=arch,seed=seed,head=head,scope=scope,opportunities=subset.sum(),
                disagree_total=((aa!=bb)&subset).sum(),disagree_known=ok.sum(),paired_switch=usable.sum(),
                cash_change=known_d.sum(),lo=lo,hi=hi,paired_excess_change=paired_excess.sum(),paired_geometry_change=paired_geom.sum()))
        for tag in ["mandatory","same_geometry_gate","own_prior_q80"]:
            a=wp_all[(arch,seed,"raw",head,tag,"all")]
            b=wp_all[(arch,seed,"residual",head,tag,"all")]
            delta=(b.cash-a.cash).to_numpy();lo,hi=interval(delta,wboot)
            directions.append(dict(arch=arch,seed=seed,head=head,scenario=tag,raw=a.cash.sum(),
                residual=b.cash.sum(),change=delta.sum(),lo=lo,hi=hi,better_weeks=(delta>EPS).sum(),worse_weeks=(delta<-EPS).sum()))
    pd.DataFrame(records).to_csv(HERE/"ranks.csv",index=False)
    pd.DataFrame(money).to_csv(HERE/"economics.csv",index=False)
    pd.DataFrame(week_rows).to_parquet(HERE/"weekly_economics.parquet",index=False)
    pd.DataFrame(directions).to_csv(HERE/"target_comparison.csv",index=False)
    pd.DataFrame(switches).to_csv(HERE/"switches.csv",index=False)
    pd.DataFrame(quantiles).to_csv(HERE/"deciles.csv",index=False)
    if len(preds):preds.to_parquet(HERE/"forecasts.parquet",index=False)
    valid=d.paired & (np.abs(d.residual)>EPS)&(np.abs(d.real_drift)>EPS)
    stats=dict(test=len(d),paired=int(d.paired.sum()),real=int(d.real_drift.notna().sum()),mirror=int(d.mirror_drift.notna().sum()),
           n_nonzero_both=int(valid.sum()),real_residual_sign_disagreement=int(((r*rp<0)&valid).sum()),
           positive_residual_negative_real=int(((r>0)&(rp<0)&valid).sum()),positive_residual_positive_real=int(((r>0)&(rp>0)&valid).sum()),
           unknown_real=int(d.real_drift.isna().sum()),common_gate_requested=int(common.sum()),common_gate_known=int((common&np.isfinite(rp)).sum()))
    (HERE/"semantics.json").write_text(json.dumps(stats,indent=2))
    print("completed",len(predicted),"architecture/seed pairs",stats,flush=True)


if __name__=="__main__":main()
