"""Chronological forecasts for excursion size and risk until reaching a frozen POI."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .prepare import OUT

KEY = ["decision_ns","side"]


def split(frame):
    return (frame.date<"2026-04-01",frame.date.between("2026-04-01","2026-05-31"),
            frame.date>="2026-06-01")


def groups(x):
    g = [k for k in x if k.startswith("g_")]
    small = [k for k in x if k.startswith(("r100_","r200_"))]
    re = [k for k in x if k.startswith(("r50_","r100_","r200_","r500_"))]
    vw = [k for k in x if k.startswith("v_")]
    # Preserve the primary ablation; novel-only quality is tested in pressure.py.
    z = [k for k in x if k.startswith(("src_","dst_")) and "_child_newq_" not in k]
    return dict(geometry=g,re100_200=g+small,four_re=g+re,four_vwap=g+re+vw,full=g+re+vw+z)


def reg(quantile=None):
    return HistGradientBoostingRegressor(max_iter=32,learning_rate=.09,max_leaf_nodes=9,
                                         min_samples_leaf=65,early_stopping=False,random_state=41,
                                         loss="squared_error" if quantile is None else "quantile",quantile=quantile)


def interval(values,dates):
    daily = pd.DataFrame({"v":values,"d":np.asarray(dates)}).dropna().groupby("d").v.agg(["sum","count"])
    if daily.empty:
        return [np.nan,np.nan]
    draw = np.random.default_rng(461).integers(len(daily),size=(1500,len(daily)))
    v = daily["sum"].to_numpy()[draw].sum(1)/daily["count"].to_numpy()[draw].sum(1)
    return np.quantile(v,[.025,.975]).tolist()


def pin(y,p,q):
    return np.maximum(q*(y-p),(1-q)*(p-y))


def label_columns():
    return pd.read_parquet(OUT/"paths.parquet")


def main():
    x = pd.read_parquet(OUT/"routes.parquet")
    paths = label_columns()
    specs = groups(x)
    scores,paired,bands,frontiers,diag,predictions = [],[],[],[],[],[]
    saved = {}
    for h in (9,30,60,90):
        f = x.merge(paths[paths.h==h],on=KEY,validate="one_to_one")
        train,cal,test = split(f)
        if h==60:
            assessment = f.loc[~train,KEY+["date"]].copy()
        for metric,q in (("pre_mae",.8),("mfe",.5),("mfe",.8),("mae",.8),("pre_dd",.8)):
            if h!=60 and (metric,q) not in (("pre_mae",.8),("mfe",.5)):
                continue
            y = f[metric].to_numpy()
            known = np.isfinite(y)
            val = cal & known
            held = test & known
            yt = y[held]
            tiers = ["constant","geometry","full"] if h!=60 else ["constant",*specs]
            losses = {}
            for name in tiers:
                if name=="constant":
                    pred = np.full(len(f),np.quantile(y[train&known],q))
                else:
                    cols = specs[name]
                    fit = reg(q).fit(f.loc[train&known,cols],y[train&known])
                    pred = fit.predict(f[cols])
                # Re-centre each fitted quantile using the immediately preceding months.
                shift = np.quantile(y[val]-pred[val],q)
                calibrated = np.maximum(0,pred+shift)
                p = calibrated[held]
                losses[name] = pin(yt,p,q)
                scores.append(dict(h=h,metric=metric,q=q,model=name,n=len(yt),train_n=(train&known).sum(),
                                   pinball=losses[name].mean(),coverage=np.mean(yt<=p),
                                   raw_coverage=np.mean(yt<=pred[held]),cal_shift=shift,
                                   mean_prediction=p.mean(),median_truth=np.median(yt)))
                if name=="full":
                    cuts = np.quantile(calibrated[cal],[.25,.75])
                    for label,mask in (("low",p<=cuts[0]),("high",p>=cuts[1])):
                        bands.append(dict(h=h,metric=metric,q=q,band=label,n=mask.sum(),
                                          pred_median=np.median(p[mask]),actual_median=np.median(yt[mask]),
                                          actual_q80=np.quantile(yt[mask],.8)))
                    if h==60:
                        tag = f"{metric}{int(q*100)}"
                        assessment[tag] = calibrated[~train]
                        saved[tag] = dict(model=fit,features=cols,shift=shift)
            contrasts = [("full","constant"),("full","geometry")]
            if h==60:
                contrasts.extend([("four_re","re100_200"),("four_vwap","four_re"),("full","four_vwap")])
            for name,base in contrasts:
                change = losses[name]-losses[base]
                lo,hi = interval(change,f.date[held])
                paired.append(dict(h=h,metric=metric,q=q,model=name,baseline=base,
                                   delta=change.mean(),ci_lo=lo,ci_hi=hi))
        supported = test & f.touch.notna()
        successes = supported & f.touch.eq(1)
        complete = test & f.complete
        diag.append(dict(h=h,routes=test.sum(),known_touch=supported.sum(),hits=successes.sum(),
                         full_path=complete.sum(),hit_rate=f.touch[supported].mean(),
                         pre_mae_median=f.pre_mae[supported].median(),pre_mae_q80=f.pre_mae[supported].quantile(.8),
                         winner_mae_median=f.pre_mae[successes].median(),winner_mae_q80=f.pre_mae[successes].quantile(.8),
                         full_mfe_median=f.mfe[complete].median(),full_mfe_q80=f.mfe[complete].quantile(.8)))
        for r in (.5,1,2):
            yes = successes & (f.pre_mae<=r*f.g_risk)
            frontiers.append(dict(h=h,risk_multiple=r,known=supported.sum(),clean=yes.sum(),
                                  clean_rate=yes.sum()/supported.sum()))
        if h==60:
            predictions.append(assessment)
    for file,records in (("quantiles",scores),("paired_risk",paired),("risk_bands",bands),
                         ("risk_frontier",frontiers),("horizons",diag)):
        pd.DataFrame(records).to_csv(OUT/(file+".csv"),index=False)
    pd.concat(predictions).to_parquet(OUT/"risk_predictions.parquet",index=False)
    joblib.dump(saved,OUT/"risk_models.joblib",compress=3)
    (OUT/"features.json").write_text(json.dumps(specs,indent=2))
    print("Risk forecasts complete",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
