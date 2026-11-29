"""Paired, closed-week comparisons of teacher choice, order and hyperparameters."""
import numpy as np
import pandas as pd
from train import HERE
from collect import auc


def successes(y,p):
    target=y.to_numpy(dtype=float)
    score=np.clip(p.to_numpy(dtype=float),1e-6,1-1e-6)
    return -target*np.log(score)-(1-target)*np.log1p(-score)


def ci(weekly,seed=1410,counts=None):
    n=len(weekly)
    if n<4:
        return [np.nan,np.nan]
    rng=np.random.default_rng(seed)
    # Moving four-week block bootstrap, non-wrapping, paired models on all rows
    # in each calendar week. Sum the original length in each pseudo-period.
    starts=rng.integers(0,n-4+1,(3000,(n+3)//4))
    index=(starts[:,:,None]+np.arange(4)).reshape(3000,-1)[:,:n]
    sampled=weekly[index].sum(axis=1)
    if counts is not None:
        sampled=sampled/np.asarray(counts)[index].sum(axis=1)
    return np.quantile(sampled,[.025,.975])


def main():
    predictions=pd.read_parquet(HERE/"predictions.parquet")
    ledger=pd.read_parquet(HERE.parent/"evaluation/ledger.parquet")
    chosen=["origin_id","signal_ns","date","scale","family","session_bucket","common","follow","opp","after_exit","y_follow","y_cash_side","side"]
    d=predictions.merge(ledger[chosen],on="origin_id",validate="many_to_one")
    d["p_trade"]=d.get("p_trade",d.p_follow).fillna(d.p_follow)
    d["ll_geom"]=successes(d.y_follow,d.p_follow)
    d["ll_cash"]=successes(d.y_cash_side,d.p_trade)
    d["cash"]=np.where(d.action.eq(0),0,np.where(d.action.eq(1),d.follow,d.opp))
    d["cash_sign"]=np.where(d.p_trade.ge(.5),d.follow,d.opp)
    d["random"]=np.nan
    comparable=d.follow.notna()&d.opp.notna()
    on=d[comparable&d.common].copy()
    by=["variant","date","scale","family","session_bucket","side"]
    rt=on.assign(ft=on.action.eq(1),it=on.action.eq(-1)).groupby(by,dropna=False)[["ft","it"]].transform("mean")
    d.loc[on.index,"random"]=rt.ft*on.follow+rt.it*on.opp
    data=[]
    for key,g in d.groupby("variant"):
        for group,title in [(g.y_follow.notna(),"seen_hit"),(g.after_exit.eq(True),"hit_after_exit"),(g.after_exit.eq(False)&g.y_follow.notna(),"hit_before_or_at_exit")]:
            f=g[group]
            data.append(dict(variant=key,scope=title,n=len(f),auc=auc(f.y_follow,f.p_follow),
                             cash_auc=auc(f.y_cash_side,f.p_trade),avg_geom_ll=f.ll_geom.mean(),avg_cash_ll=f.ll_cash.mean()))
    pd.DataFrame(data).to_csv(HERE/"label_mismatch.csv",index=False)
    specs=[("base","no_break_feature"),("step_lr","base"),("two_layers","base"),("orderless","base"),
           ("dropout0","base"),("dropout35","base"),("small_batch","base"),("low_lr","base"),
           ("wide","base"),("money_gradient","base"),("adaptive","base"),("side_cash","side_geometry"),
           ("side_cash_weighted","side_cash"),("side_cash","side_cash_without_break"),("rolling4","base"),
           ("seed2","base"),("seed2","seed2_no_break"),("own_break","base"),("own_break","no_break_feature")]
    out=[]; summary=[]
    for name,g in d.groupby("variant"):
        f=g[g.common&g.follow.notna()&g.opp.notna()].sort_values("signal_ns" if "signal_ns" in g else "origin_id")
        groups=f.groupby("fold",sort=True)
        gaps=groups.cash.sum()-groups.random.sum()
        lo,hi=ci(gaps.to_numpy())
        equity=np.r_[0.,f.cash.cumsum().to_numpy()]
        summary.append(dict(variant=name,matured=len(f),known_taken=f.action.ne(0).sum(),weeks=len(gaps),
            cash=f.cash.sum(),random=f.random.sum(),cash_ex_best_week=f.cash.sum()-groups.cash.sum().max(),
            gap_vs_random=gaps.sum(),lo=lo,hi=hi,positive_weeks=groups.cash.sum().gt(0).sum(),
            cash_always_choose=f.cash_sign.sum(),drawdown=(np.maximum.accumulate(equity)-equity).max(),
            geom_ll=g.ll_geom.mean(),cash_ll=g.ll_cash.mean(),
            cash_auc=auc(g.y_cash_side,g.p_trade),geom_auc=auc(g.y_follow,g.p_follow)))
    pd.DataFrame(summary).to_csv(HERE/"single_position.csv",index=False)
    for left,right in specs:
        selected=d[d.variant.isin([left,right])]
        if selected.variant.nunique()!=2: continue
        for metric,part in [("ll_geom",selected),("ll_cash",selected),
                            ("cash",selected[selected.common&selected.follow.notna()&selected.opp.notna()]),
                            ("cash_sign",selected[selected.common&selected.follow.notna()&selected.opp.notna()])]:
            wide=part.pivot(index=["fold","origin_id"],columns="variant",values=metric).dropna()
            if not len(wide): continue
            diff=wide[left]-wide[right]
            week=diff.groupby(level=0).sum()
            counts=diff.groupby(level=0).count().to_numpy() if metric.startswith("ll") else None
            lo,hi=ci(week.to_numpy(),counts=counts)
            out.append(dict(left=left,right=right,metric=metric,known=len(wide),weeks=len(week),
                sum=diff.sum(),mean=diff.mean(),lo=lo,hi=hi,positive_week=(week>0).sum(),negative_week=(week<0).sum()))
    pd.DataFrame(out).to_csv(HERE/"paired_effects.csv",index=False)


if __name__=="__main__": main()
