import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, brier_score_loss
from threadpoolctl import threadpool_limits

from .atlas_stats import joined, weekly_series
from .build import ARMS, OUT


def design(f):
    base = f[["distance","spread","side","range5","minutes"]].copy()
    for clock in ("clock","next_clock"):
        base = base.join(pd.get_dummies(f[clock],prefix=clock,dtype=float))
    for lag in ("drift5","drift30"):
        base[lag] = f[lag]*f.side
    for step in (2,10,20):
        base["round_"+str(step)] = f.bin.mod(step).eq(0)
    history = f[[c for c in f if c.startswith(("pw_","cw_")) or c.endswith("covered_days") or c=="current_prior_days"]]
    setups={"geometry":base,"place":base.join(history)}
    for mode,bank in (("map","clock"),("placebo","shift")):
        cols = [c for c in f if c.startswith(bank+"_") and c not in ("clock_signal",)]
        setups[mode] = setups["place"].join(f[cols],rsuffix="_origin")
    return setups


def fit():
    f = joined()
    sets = design(f)
    train = f.period.eq("train")
    predictions = f[["rid","day","week","period","now"]].copy()
    scores, models = [], {}
    for name,x in sets.items():
        for target in ("hit","bounce_rate",*ARMS):
            cash = target in ARMS
            if cash and name not in ("geometry","map"):
                continue
            y = f[target+"_cash"].where(f[target+"_status"].ne(0),0.) if cash else f[target]
            fit_mask = train & y.notna()
            if cash:
                fit_mask &= f.clock_n.gt(0) & f.distance.between(3,10)
            args = dict(max_iter=55,max_leaf_nodes=9,min_samples_leaf=110,l2_regularization=5.,
                        learning_rate=.08,early_stopping=False,random_state=4815)
            model = HistGradientBoostingRegressor(**args) if cash else HistGradientBoostingClassifier(**args)
            model.fit(x.loc[fit_mask],y.loc[fit_mask])
            pred = model.predict(x) if cash else model.predict_proba(x)[:,1]
            predictions[name+"_"+target]=pred
            models[name+"_"+target]=model
            if cash:
                continue
            for period in ("july","test"):
                for population,eligible in (("all",np.ones(len(f),bool)),("named",f.clock_n.gt(0))):
                    mask=f.period.eq(period)&eligible&y.notna()
                    scores.append(dict(model=name,target=target,period=period,population=population,n=mask.sum(),
                                       positive=y[mask].mean(),auc=roc_auc_score(y[mask],pred[mask]),
                                       brier=brier_score_loss(y[mask],pred[mask])))
    predictions.to_parquet(OUT/"forecasts.parquet",index=False,compression="zstd")
    pd.DataFrame(scores).to_csv(OUT/"model_scores.csv",index=False)
    joblib.dump(models,OUT/"models.joblib",compress=3)
    (OUT/"model_inputs.json").write_text(json.dumps({k:list(v.columns) for k,v in sets.items()},indent=2),encoding="utf8")


def correlations():
    f=joined()
    pred=pd.read_parquet(OUT/"forecasts.parquet")
    for m in ("hit","bounce_rate"):
        f[m+"_resid"]=f[m]-pred.set_index("rid").loc[f.rid,"geometry_"+m].to_numpy()
    named=f[f.clock_n>0]
    groups=weekly_series(named,["symbol","bin"],"same_price")
    groups+=weekly_series(named,["symbol","bin","side"],"same_price_and_side")
    routes=pd.read_parquet(OUT/"route_trials.parquet").merge(f[["rid","hit_resid","bounce_rate_resid"]],on="rid")
    routes=routes[routes.age.ne("fresh")].drop_duplicates(["rid","source","clock"])
    groups+=weekly_series(routes,["source","clock"],"same_clock_pair")
    pd.DataFrame(groups).to_csv(OUT/"week_correlations.csv",index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        fit()
