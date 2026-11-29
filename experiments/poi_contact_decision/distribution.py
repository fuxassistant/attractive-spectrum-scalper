"""Factor the reaction-time value into sign probability and conditional magnitudes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

import account
from model import POSITION, PATH, CONTEXT, PARAMS, MATURITY_NS


SOURCE=Path(__file__).resolve().parents[2]/"research_results/poi_contact_decision/reaction"
DEST=SOURCE/"distribution"
NAMES = POSITION+PATH+CONTEXT+["reaction_sign","since_contact_s","contact_mark","contact_spread"]


def fit_predict(past,current):
    cutoff=int(current.signal_ns.min())
    y=past.close_cash-past.hold_cash
    mature=past.entry_ns+MATURITY_NS
    known = past.eligible & y.notna() & (mature<cutoff)
    train=past[known]
    value=y[known].to_numpy()
    positive=value>0
    assert train.decision_ns.max()<cutoff and mature[known].max()<cutoff
    x=train[NAMES].to_numpy(float)
    now=current[current.eligible]
    test=now[NAMES].to_numpy(float)
    p=HistGradientBoostingClassifier(**PARAMS).fit(x,positive).predict_proba(test)[:,1]
    def magnitude(mask, sign):
        clf=HistGradientBoostingRegressor(**PARAMS).fit(x[mask],sign*value[mask])
        return np.maximum(0.,clf.predict(test))
    gain=magnitude(positive,1)
    loss=magnitude(~positive,-1)
    pred=now[["origin_id"]].copy()
    pred["p"],pred["gain"],pred["loss"]=p,gain,loss
    pred["score_full"]=p*gain-(1-p)*loss
    simple=pd.DataFrame({"sign":train.reaction_sign, "y":value})
    grouped=simple.groupby("sign")["y"]
    prob=grouped.apply(lambda s:(s>0).mean())
    plus=grouped.apply(lambda s:s[s>0].mean())
    minus=grouped.apply(lambda s:-s[s<=0].mean())
    pred["reaction_p"]=now.reaction_sign.map(prob)
    pred["reaction_gain"]=now.reaction_sign.map(plus)
    pred["reaction_loss"]=now.reaction_sign.map(minus)
    pred["score_reaction"]=pred.reaction_p*pred.reaction_gain-(1.-pred.reaction_p)*pred.reaction_loss
    np.testing.assert_allclose(pred.score_reaction,now.reaction_sign.map(grouped.mean()),atol=1e-10)
    assert pred.notna().all().all()
    out=current[["origin_id","fold_id","decision_ns"]].merge(pred,how="left",on="origin_id",validate="one_to_one")
    return out,dict(train=len(train),gains=int(positive.sum()),training_cut=cutoff,
                    last_maturity=int(mature[known].max()),output=len(now))


def assess(frame, forecasts, old, period):
    d=frame.merge(forecasts.drop(columns=["fold_id","decision_ns"]),on="origin_id",validate="one_to_one")
    d=d.merge(old[["origin_id","score_full"]].rename(columns={"score_full":"direct_mean"}),
              on="origin_id",validate="one_to_one")
    known=d[d.eligible & d.close_cash.notna() & d.hold_cash.notna()].copy()
    y=known.close_cash-known.hold_cash
    k=len(known)
    observed=y>0
    results=[]
    rel=[]
    for head,prob,pay in [("hurdle",known.p,known.score_full),("reaction_only",known.reaction_p,known.score_reaction)]:
        # Under ideal symmetric, driftless diffusion with a fixed TP8/SL4, the distance ratio
        # provides a sign-probability diagnostic. It is never used to request an action.
        buckets=pd.cut(prob,np.linspace(0,1,11),include_lowest=True,labels=False)
        realised_sign=pd.DataFrame({"p":prob,"win":observed}).groupby(buckets).agg(
            p=("p","mean"),observed=("win","mean"),n=("p","count"))
        ece=float((realised_sign.n*(realised_sign.p-realised_sign.observed).abs()).sum()/k)
        results.append(dict(period=period,model=head,known=k,probability_mean=prob.mean(),observed=observed.mean(),
                            auc=roc_auc_score(observed,prob),brier=brier_score_loss(observed,prob),ece=ece,
                            reward_mse=np.mean((pay-y)**2),reward_rho=spearmanr(y,pay).statistic,
                            reward_mean=pay.mean(),actual_mean=y.mean(),pair_close_fraction=(pay>0).mean()))
        for b,row in realised_sign.iterrows():
            rel.append(dict(period=period,model=head,bin=int(b),**row.to_dict()))
    barrier=(8.-known.mark)/12
    direct=dict(period=period,known=k,old_direct_mse=float(np.mean((known.direct_mean-y)**2)),
                old_direct_rho=float(spearmanr(known.direct_mean,y).statistic),
                geometry_auc=roc_auc_score(observed,barrier),geometry_brier=brier_score_loss(observed,barrier.clip(0,1)))
    cond=[]
    for direction,g in known.groupby("reaction_sign"):
        delta=g.close_cash-g.hold_cash
        yes=delta>0
        cond.append(dict(period=period,reaction=int(direction),n=len(g),probability=float(yes.mean()),
                         auc_within=roc_auc_score(yes,g.p),pred_p=g.p.mean(),positive_size=delta[yes].mean(),
                         negative_size=-delta[~yes].mean(),predicted_gain_on_gain=g.loc[yes,"gain"].mean(),
                         predicted_loss_on_loss=g.loc[~yes,"loss"].mean(),actual_mean=delta.mean()))
    return results,rel,cond,direct


def binary_intervals():
    """Block resampling by time, retaining ties and all overlapping proposals."""
    out=[]
    for period,data_file,pred_file in [("history","origins.parquet","predictions.parquet"),
                                       ("forward","forward.parquet","forward_predictions.parquet")]:
        d=pd.read_parquet(DEST/data_file)
        p=pd.read_parquet(DEST/pred_file)[["origin_id","p","reaction_p"]]
        d=d.merge(p,on="origin_id",validate="one_to_one")
        d=d[d.eligible & d.hold_cash.notna() & d.close_cash.notna()]
        y=(d.close_cash>d.hold_cash).to_numpy().astype(float)
        block,categories=pd.factorize(d.fold_id if period=="history" else d.date,sort=True)
        n=len(categories)
        rng=np.random.default_rng(202611)
        if period=="history":
            draws=((rng.integers(0,n,(800,11))[:,:,None]+np.arange(4))%n).reshape(800,44)
        else:
            draws=rng.integers(0,n,(800,n))
        aucs={}
        for name,values in [("full",d.p),("reaction",d.reaction_p),("geometry",(8-d.mark)/12)]:
            ranks=np.unique(values,return_inverse=True)[1]
            groups=ranks.max()+1
            a=[]
            for draw in draws:
                w=np.bincount(draw,minlength=n)[block]
                yes=np.bincount(ranks,weights=w*y,minlength=groups)
                no=np.bincount(ranks,weights=w*(1-y),minlength=groups)
                u=(yes*(np.cumsum(no)-.5*no)).sum()
                a.append(u/(yes.sum()*no.sum()))
            aucs[name]=np.asarray(a)
        for comparison,values in [("full",aucs["full"]),("full_minus_reaction",aucs["full"]-aucs["reaction"]),
                                  ("full_minus_geometry",aucs["full"]-aucs["geometry"])]:
            lo,hi=np.quantile(values,[.025,.975])
            out.append(dict(period=period,comparison=comparison,lo=lo,hi=hi,draws=len(values)))
    pd.DataFrame(out).to_csv(DEST/"binary_intervals.csv",index=False)


def main():
    DEST.mkdir(exist_ok=True)
    features=json.loads((SOURCE/"features.json").read_text())
    assert NAMES==sum(features.values(),[])
    for fname in ["origins.parquet","forward.parquet"]:
        original=SOURCE/fname
        target=DEST/fname
        if not target.exists():
            target.hardlink_to(original)
        elif not original.samefile(target):
            raise ValueError(f"Input lineage mismatch: {target}")
    hist=pd.read_parquet(SOURCE/"origins.parquet")
    forward=pd.read_parquet(SOURCE/"forward.parquet")
    pred=[]
    cuts=[]
    for fold in range(45):
        now=hist[hist.fold_id==fold] if fold<44 else forward
        out,receipt=fit_predict(hist[hist.fold_id<fold],now)
        cuts.append(dict(fold=fold,**receipt))
        if fold==44:
            f_pred=out
        else:
            pred.append(out)
    metrics,reliability,slices,diagnostics=[],[],[],[]
    for period,source,now,forecasts in [("history","predictions.parquet",hist[hist.fold_id>=0],pd.concat(pred)),
                                         ("forward","forward_predictions.parquet",forward,f_pred)]:
        forecasts.to_parquet(DEST/source,index=False)
        m,rel,cond,other=assess(now,forecasts,pd.read_parquet(SOURCE/source),period)
        metrics.extend(m)
        reliability.extend(rel)
        slices.extend(cond)
        diagnostics.append(other)
    pd.DataFrame(metrics).to_csv(DEST/"metrics.csv",index=False)
    pd.DataFrame(reliability).to_csv(DEST/"reliability.csv",index=False)
    pd.DataFrame(slices).to_csv(DEST/"response.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(DEST/"controls.csv",index=False)
    pd.DataFrame(cuts).to_csv(DEST/"cuts.csv",index=False)
    binary_intervals()
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)
    for shadow in [False,True]:
        for period in ["history","forward"]:
            account.evaluate(period,shadow,DEST)
    (DEST/"receipt.json").write_text(json.dumps(dict(features=NAMES,params=PARAMS,threshold=0,folds=45,
            no_threshold_search=True,sources={n:hashlib.sha256((DEST/n).read_bytes()).hexdigest()
                                              for n in ["origins.parquet","forward.parquet","predictions.parquet","forward_predictions.parquet"]}),indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
