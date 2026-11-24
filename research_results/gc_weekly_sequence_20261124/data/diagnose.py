"""Calibration drift and pooled versus within-mechanic diagnostics of the stack feature."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,brier_score_loss
from scipy.special import logit,expit

HERE=Path(__file__).resolve().parent


def metrics(g,target,score):
    valid=g[[target,score]].dropna()
    y=valid[target].to_numpy(); p=valid[score].to_numpy()
    if not len(valid): return dict(n=0,auc=np.nan,brier=np.nan,observed=np.nan,predicted=np.nan)
    return dict(n=len(y),auc=roc_auc_score(y,p) if np.unique(y).size==2 else np.nan,
                brier=brier_score_loss(y,p),observed=y.mean(),predicted=p.mean())


def main():
    z=np.load(HERE/"arrays.npz"); d=pd.read_parquet(HERE/"meta.parquet")
    d["p"]=z["p_break"]; d["y"]=z["y_break"]
    d["direction"]=z["y_dir"][:,1]
    d["weak_follow"]=(d.follow.lt(0)).where(d.follow.notna()).astype(float)
    d["p_low"]=1.-d.p
    d["base"]=d.scale.astype(int).astype(str)+"/"+d.family
    d["prior"]=np.nan
    d["session_prior"]=np.nan
    d["p_recent"]=np.nan
    d["fold_name"]=""
    # Include October OOF warmup so a second-stage model may train its first
    # November generation with the same historically available calibration.
    weeks=pd.read_csv(HERE/"break_oof_weeks.csv").to_dict("records")
    for w in weeks:
        if w["scored"]==0:
            continue
        train=d.iloc[:w["train_stop"]].dropna(subset=["y"])
        ix=np.arange(w["test_start_idx"],w["test_stop"])
        test=d.iloc[ix]
        base=train.groupby("base").y.mean()
        per=train.groupby(["base","session_bucket"]).y.agg(["count","sum"]).reset_index()
        per["prior"]=(per["sum"]+64*per.base.map(base))/(per["count"]+64.)
        per=per.set_index(["base","session_bucket"]).prior
        d.loc[ix,"prior"]=test.base.map(base).fillna(train.y.mean()).to_numpy()
        rates=per.reindex(pd.MultiIndex.from_frame(test[["base","session_bucket"]])).to_numpy()
        d.loc[ix,"session_prior"]=np.where(np.isfinite(rates),rates,d.loc[ix,"prior"])
        reference=train[train.signal_ns.ge(test.signal_ns.iat[0]-28*24*3600*10**9)&train.p.notna()]
        for mech,grp in test.groupby("base"):
            recent=reference[reference.base.eq(mech)]
            # Offset only, within-week ordering cannot change. Fixed N(0,1/10)
            # prior on log-odds adjustment to shrink sparse mechanics and first weeks.
            score=logit(np.clip(recent.p.to_numpy(dtype=float),1e-5,1-1e-5))
            y=recent.y.to_numpy()
            b=0.
            for _ in range(6):
                q=expit(score+b)
                b=np.clip(b+(np.sum(y-q)-10*b)/(np.sum(q*(1-q))+10),-2.,2.)
            d.loc[grp.index,"p_recent"]=expit(logit(np.clip(grp.p.to_numpy(),1e-5,1-1e-5))+b)
        d.loc[ix,"fold_name"]=w["test_start"]
    columns=["origin_id","fold_id","date","base","p","p_recent","prior","session_prior"]
    d.loc[d.fold_id.lt(0),columns].to_parquet(HERE/"break_calibrated_warmup.parquet",index=False)
    d=d[d.fold_id.ge(0)].copy(); d["month"]=d.date.str[:7]
    scores=[]; drift=[]; direction=[]
    for period,g in [("pooled",d),*d.groupby("month"),*d.groupby("fold_name")]:
        for mech,sub in [("all",g),*g.groupby("base")]:
            for s in ["p","prior","session_prior","p_recent"]:
                scores.append(dict(period=period,mechanic=mech,score=s,**metrics(sub,"y",s)))
            for target,orientation in [("direction","p_low"),("weak_follow","p")]:
                mask=np.isfinite(sub[target])
                val=sub.loc[mask,target]
                a=roc_auc_score(val,sub.loc[mask,orientation]) if val.nunique()>1 else np.nan
                direction.append(dict(period=period,mechanic=mech,target=target,score=orientation,n=mask.sum(),auc=a))
        if period in ["pooled",*d.month.unique()]:
            boundaries=[0.,.5,.75,.90,.95,1.000001]
            for lo,hi in zip(boundaries,boundaries[1:]):
                h=g[(g.p>=lo)&(g.p<hi)]
                obs=h.dropna(subset=["y"])
                drift.append(dict(period=period,p_min=lo,p_max=hi,n=len(h),known=len(obs),
                                  p=obs.p.mean(),actual=obs.y.mean(),error=obs.p.mean()-obs.y.mean()))
    pd.DataFrame(scores).to_csv(HERE/"break_prior_comparison.csv",index=False)
    pd.DataFrame(drift).to_csv(HERE/"break_reliability.csv",index=False)
    pd.DataFrame(direction).to_csv(HERE/"break_vs_direction_cash.csv",index=False)
    d[columns].to_parquet(HERE/"break_calibrated.parquet",index=False)
    print(pd.DataFrame(scores).query("period=='pooled'").round(4).to_string(index=False))
    print(pd.DataFrame(direction).query("period=='pooled'").round(4).to_string(index=False))


if __name__=="__main__": main()
