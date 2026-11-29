"""Can a trader tell, at the retest, that either direction is worth attempting?"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.poi_route_risk.prepare import CACHE, NS
from experiments.poi_selfcrit_90.scores import day_interval
from .series import BASE, OUT


def snapshots():
    events=pd.read_parquet(OUT/"series_activity.parquet").query("cut_ns > 0")
    fills=pd.read_parquet(BASE/"fills.parquet",filters=[("latency_ms","==",100)])
    events=events.merge(fills[["episode_id","side","paid","exit_ns","seg"]],on="episode_id",validate="one_to_one")
    rows=[]
    for date,g in events.groupby("date"):
        s=pd.read_parquet(CACHE/date/"seconds.parquet")
        mid=(s.ask+s.bid).to_numpy()*.5
        t=s.t.to_numpy()
        for r in g.itertuples():
            j=t.searchsorted(r.cut_ns)
            assert t[j]==r.cut_ns
            i=t.searchsorted(r.exit_ns,"right")
            window=(mid[i:j+1]-r.paid)*r.side/r.risk
            assert np.all(s.seg.iloc[i:j+1]==r.seg)
            rows.append(dict(episode_id=r.episode_id,age=r.delay_s,reclaimed=int(r.state=="reclaim"),
                risk=r.risk,loss=r.initial_loss/r.risk,minute=(r.cut_ns%int(86400*NS))/(60*NS),
                spread=(s.ask.iat[j]-s.bid.iat[j])/r.risk,inside_fraction=np.mean(window>=0),
                deepest=window.min(),highest=window.max(),speed=window[-1]-window[max(0,len(window)-6)],
                vw60=(mid[j]-s.vw60.iat[j])*r.side/r.risk,vw300=(mid[j]-s.vw300.iat[j])*r.side/r.risk))
    return events.merge(pd.DataFrame(rows),on="episode_id",suffixes=("","_input"),validate="one_to_one")


def main():
    f=snapshots()
    resolved=f[["same","flip"]].notna().all(axis=1)
    either=f[["same","flip"]].max(axis=1)>1.e-8
    unique=(f.same>1.e-8) ^ (f.flip>1.e-8)
    small=["age","reclaimed","risk","loss","minute","spread"]
    extra=["inside_fraction","deepest","highest","speed","vw60","vw300"]
    reports=[];outputs=[]
    for task,label,mask in (("either_profitable",either,resolved),("same_given_one_winner",f.same>1.e-8,resolved&unique)):
        train=mask&f.split.eq("cal");test=mask&f.split.eq("test")
        target=label[test].to_numpy(dtype=float)
        prior=label[train].mean()
        for arm,features in (("prior",[]),("simple",small),("path",small+extra)):
            prediction=np.full(test.sum(),prior)
            if features:
                model=HistGradientBoostingClassifier(max_iter=12,max_leaf_nodes=3,min_samples_leaf=24,
                          l2_regularization=3,early_stopping=False,random_state=711)
                model.fit(f.loc[train,features],label[train])
                prediction=model.predict_proba(f.loc[test,features])[:,1]
            loss=(prediction-target)**2
            d=loss-(prior-target)**2
            lo,hi=day_interval(d,f.loc[test,"date"])
            reports.append(dict(task=task,arm=arm,train_n=train.sum(),test_n=test.sum(),train_freq=prior,
                test_freq=target.mean(),auc=roc_auc_score(target,prediction),brier=loss.mean(),
                change_vs_prior=d.mean(),lo=lo,hi=hi))
            outputs.append(pd.DataFrame(dict(episode_id=f.loc[test,"episode_id"],task=task,arm=arm,p=prediction)))
    pd.DataFrame(reports).to_csv(OUT/"opportunity_scores.csv",index=False)
    pd.concat(outputs,ignore_index=True).to_parquet(OUT/"opportunity_predictions.parquet",index=False)
    check_gate(f,small+extra,resolved,either,unique)


def check_gate(f,fields,resolved,either,unique):
    """Exploratory one-retry policy; forecasts at all cutoffs, even with a censored later fill."""
    def fit(train,y):
        m=HistGradientBoostingClassifier(max_iter=12,max_leaf_nodes=3,min_samples_leaf=24,
                      l2_regularization=3,early_stopping=False,random_state=711)
        m.fit(f.loc[train,fields],y[train])
        return m.predict_proba(f[fields])[:,1]
    early=f.date.lt("2026-05-01")
    may=f.date.ge("2026-05-01") & f.split.eq("cal")
    cutoff=np.quantile(fit(early&resolved,either)[may],.80)
    cal=f.split.eq("cal")
    chance=fit(cal&resolved,either)
    same=fit(cal&resolved&unique,f.same.gt(1.e-8))
    test=f.split.eq("test")
    pred=f.loc[test,["episode_id","same","flip"]].copy()
    pred["activity"]=chance[test]
    pred["p_same_given_one"]=same[test]
    pred["active"]=pred.activity>=cutoff
    known=pred.dropna(subset=["same","flip"]).copy()
    known["has_winner"]=known[["same","flip"]].max(axis=1)>1.e-8
    known.groupby("active").has_winner.agg(["size","sum","mean"]).to_csv(OUT/"opportunity_coverage.csv")
    roots=pd.read_parquet(OUT/"series_paths.parquet").query("split=='test' and latency_ms==100 and arm=='once'")
    activity=pd.read_parquet(OUT/"series_activity.parquet")[["episode_id","state"]]
    joined=roots.merge(activity,on="episode_id",how="left",validate="one_to_one").merge(
        pred,on="episode_id",how="left",validate="one_to_one")
    joined["active"]=joined.active.eq(True)&(joined.first_cash+joined.budget>=joined.budget/7-1.e-8)
    result=[]
    for name,choice in (("learn_side",joined.p_same_given_one>=.5),("original_side",True),("reverse",False)):
        payoff=np.where(choice,joined.same,joined.flip)
        delta=np.where(joined.active,payoff,0.)
        unknown=joined.cash.isna()|joined.state.eq("unknown")|~np.isfinite(delta)
        g=joined[~joined.date.isin(joined.loc[unknown,"date"])].copy()
        d=delta[g.index]
        ci=day_interval(d,g.date)
        result.append(dict(rule=name,cutoff=cutoff,all_active=joined.active.sum(),unknown=unknown.sum(),
            common_days=g.date.nunique(),n=len(g),traded=g.active.sum(),first=g.cash.sum(),delta=d.sum(),
            mean=d.mean(),lo=ci[0],hi=ci[1]))
    pd.DataFrame(result).to_csv(OUT/"opportunity_gate.csv",index=False)
    pred.to_parquet(OUT/"opportunity_gate_predictions.parquet",index=False)


if __name__=="__main__":
    with threadpool_limits(2):
        main()
