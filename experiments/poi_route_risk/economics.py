"""One reserved account slot; side and stop width compete at the same decision time."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from .learn import KEY,groups,reg,split,interval
from .prepare import NS,OUT


def reserve(best,threshold):
    next_free = -1
    ids = []
    for row in best.itertuples():
        if row.decision_ns>=next_free and row.score>=threshold:
            ids.append(row.Index)
            next_free = row.decision_ns+3602*NS
    return best.loc[ids].copy()


def cash(trades):
    wide = trades.width.to_numpy()==2
    return np.where(wide,trades.wide_cash,trades.base_cash)


def grade(trades,days):
    pnl = cash(trades)
    rr = pnl/(trades.width.to_numpy()*trades.g_risk.to_numpy())
    known = np.isfinite(rr)
    daily = pd.DataFrame({"r":rr,"d":trades.date}).groupby("d").r.sum().reindex(days,fill_value=0.)
    lo,hi = interval(daily.to_numpy(),days)
    eq = np.r_[0,np.cumsum(rr[known])]
    return dict(signals=len(trades),known=known.sum(),unknown=(~known).sum(),
                wide=(trades.width==2).sum(),long=(trades.side==1).sum(),
                fixed_unit_usd_oz=np.nansum(pnl),sum_R=np.nansum(rr),dd_R=(np.maximum.accumulate(eq)-eq).max(),
                usd_oz_per_trade=np.nanmean(pnl) if known.any() else np.nan,
                R_per_day=daily.mean(),ci_lo=lo,ci_hi=hi)


def main():
    x = pd.read_parquet(OUT/"routes.parquet")
    p = pd.read_parquet(OUT/"paths.parquet")
    f = x.merge(p[p.h==60],on=KEY,validate="one_to_one")
    risk = pd.read_parquet(OUT/"risk_predictions.parquet")[KEY+["pre_mae80"]]
    f = f.merge(risk,on=KEY,how="left",validate="one_to_one")
    # Matched alternatives always exist at admission. Future outcomes are unrestricted.
    f = f[f.groupby("decision_ns").side.transform("size")==2].copy()
    train,cal,test = split(f)
    sets = groups(x)
    out,checks,saved = [],[],{}
    days = sorted(f.date[test].unique())
    for tier in ("geometry","full"):
        cols = sets[tier]
        for width,style in ((1,"base"),(2,"wide")):
            ok = f[style+"_cash"].notna()
            y = f[style+"_cash"]/(width*f.g_risk)
            fit = reg().fit(f.loc[train&ok,cols],y[train&ok])
            cls = HistGradientBoostingClassifier(max_iter=32,max_leaf_nodes=9,min_samples_leaf=65,
                                                 learning_rate=.09,early_stopping=False,random_state=41)
            cls.fit(f.loc[train&ok,cols],f.loc[train&ok,style+"_kind"])
            idx = {cl:j for j,cl in enumerate(cls.classes_)}
            prob = cls.predict_proba(f.loc[~train,cols])
            m = f.loc[~train,KEY+["date","g_risk","pre_mae80","base_cash","wide_cash","base_kind","wide_kind"]].copy()
            m["pred_r"] = fit.predict(f.loc[~train,cols])
            m["p_target"],m["p_stop"] = prob[:,idx["target"]],prob[:,idx["stop"]]
            m["tier"],m["width"] = tier,width
            m["score"] = m.pred_r-.1*m.p_stop
            if tier=="full":
                m["score"] -= .1*(m.pre_mae80/(width*m.g_risk)-1).clip(0,4)
            held = m.date.ge("2026-06-01") & m[style+"_cash"].notna()
            actual = (m.loc[held,style+"_kind"]=="target")
            checks.append(dict(tier=tier,width=width,n=held.sum(),auc_clean=roc_auc_score(actual,m.p_target[held]),
                               brier=brier_score_loss(actual,m.p_target[held])))
            out.append(m)
            saved[tier,style] = (cols,fit,cls)
    all_actions = pd.concat(out,ignore_index=True)
    joblib.dump(saved,OUT/"action_models.joblib",compress=3)
    all_actions.to_parquet(OUT/"action_predictions.parquet",index=False)
    pd.DataFrame(checks).to_csv(OUT/"clean_target.csv",index=False)
    reports,ledger,calib,paired = [],[],[],[]
    for label,tier,widths in (("ordinary","geometry",[1]),("joint","full",[1,2])):
        candidates = all_actions[(all_actions.tier==tier)&all_actions.width.isin(widths)]
        best = candidates.sort_values(["decision_ns","score","width","side"],ascending=[True,False,True,True])
        best = best.drop_duplicates("decision_ns")
        dev = best[best.date<"2026-06-01"]
        later = best[best.date>="2026-06-01"]
        cuts = (-.2,0.,.1,.25,.5)
        score,cut = 0.,np.inf
        for threshold in cuts:
            stats = grade(reserve(dev,threshold),sorted(dev.date.unique()))
            calib.append(dict(model=label,threshold=threshold,**stats))
            if stats["known"]>=25 and stats["ci_lo"]>0 and stats["R_per_day"]>score:
                score,cut = stats["R_per_day"],threshold
        for mode,threshold in (("strict",cut),("favorable",dev.score.quantile(.75))):
            pick = reserve(later,threshold)
            name = f"{label}_{mode}"
            reports.append(dict(policy=name,threshold=threshold,**grade(pick,days)))
            ledger.append(pick.assign(policy=name))
            if name=="joint_favorable":
                same = pick.assign(width=1)
                reverse = pick[KEY].assign(side=-pick.side).merge(f,on=KEY,validate="one_to_one")
                reverse["width"] = 1
                for tag,alt in (("matched_base_stop",same),("matched_wide_stop",pick.assign(width=2)),
                                ("matched_reverse_base",reverse)):
                    reports.append(dict(policy=tag,threshold=np.nan,**grade(alt,days)))
                    delta = cash(pick)/(pick.width*pick.g_risk).to_numpy()-cash(alt)/(alt.width*alt.g_risk).to_numpy()
                    lo,hi = interval(delta,pick.date)
                    fixed = cash(pick)-cash(alt)
                    paired.append(dict(reference=tag,common=np.isfinite(delta).sum(),delta_sum_R=np.nansum(delta),
                                       fixed_unit_delta=np.nansum(fixed),mean_delta_R=np.nanmean(delta),
                                       ci_lo=lo,ci_hi=hi))
    empty = all_actions.iloc[:0]
    reports.append(dict(policy="WAIT",threshold=np.inf,**grade(empty,days)))
    pd.DataFrame(calib).to_csv(OUT/"policy_calibration.csv",index=False)
    pd.DataFrame(reports).to_csv(OUT/"policy.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"policy_paired.csv",index=False)
    pd.concat(ledger,ignore_index=True).to_parquet(OUT/"decisions.parquet",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
