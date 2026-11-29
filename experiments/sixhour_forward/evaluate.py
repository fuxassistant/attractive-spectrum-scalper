"""Frozen cross-date scoring, one-position accounts and frequency-matched controls."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.adaptive_poi_route.learn import daily_results
from experiments.poi_reversal_cost.build import OUT as OLD
from experiments.poi_reversal_cost.controls import trade
from experiments.poi_reversal_cost.report import account
from experiments.session_poi_profile.study import ridge
from .source import OUT


def forecast(x):
    geometry = ["remain","minutes","side","kind","clock"]
    old = pd.read_parquet(OLD/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'").reset_index(drop=True)
    archival = pd.read_parquet(OLD/"predictions.parquet").query("model=='geometry'").set_index("id").prob
    tr = old.split.eq("train")
    all_x = pd.concat([old[geometry],x[geometry]],ignore_index=True)
    fit = pd.Series(False,index=all_x.index)
    fit.iloc[:len(old)] = tr.to_numpy()
    y = old.returns.reindex(all_x.index)
    s = x.copy()
    thresholds = {}
    for name,fields in (("geometry",geometry),("distance_time",["remain","minutes"])):
        with threadpool_limits(limits=1):
            pred = ridge(all_x[fields],y,fit).clip(0,1)
        if name=="geometry":
            np.testing.assert_allclose(pred[:len(old)],archival.loc[old.id],atol=1e-9,rtol=0.)
        s[name] = pred[len(old):]
        thresholds[name] = dict(zip(("wide","strict"),np.quantile(pred[fit],[.25,.75])))
    bins = old.loc[tr,"remain"].quantile([.25,.5,.75]).to_numpy()
    return s,thresholds,bins


def weeks(d):
    dt=pd.to_datetime(d.index)
    wk=(dt-pd.to_timedelta(dt.weekday,unit="D")).strftime("%Y-%m-%d")
    w=d.groupby(wk).agg(days=("net","size"),settled_days=("net","count"),known_net=("known_fill_sum","sum"),
                         orders=("attempts","sum"),unknown=("unknown","sum"))
    w["net"]=w.known_net.where(w.settled_days==w.days)
    w["five_dates"]=w.days==5
    w.index.name="week"
    return w


def totals(d,w,ledger):
    net=d.net.dropna()
    settled=ledger.pnl.dropna()
    curve=np.r_[0.,settled.cumsum().to_numpy()]
    return dict(days=len(d),complete_days=len(net),trades=len(ledger),unknown=ledger.pnl.isna().sum(),
                active_days=d.attempts.gt(0).sum(),two_days=d.attempts.ge(2).sum(),
                three_days=d.attempts.ge(3).sum(),attempts_day_median=d.attempts.median(),
                net=net.sum() if len(net)==len(d) else np.nan,known_trade_sum=settled.sum(),best_day=net.max(),
                no_best_day=(net.sum()-net.max() if len(net)==len(d) else np.nan),worst_day=net.min(),
                positive_days=net.gt(0).sum(),day_median=net.median(),
                week_median=w.net.median(),week_complete=w.net.notna().sum(),week_positive=w.net.gt(0).sum(),
                week_five_median=w[w.five_dates].net.median(),week_five_complete=w[w.five_dates].net.count(),
                worst_trade=settled.min(),settled_drawdown=np.max(np.maximum.accumulate(curve)-curve))


def null_control(s,dates,bins,flag,seed):
    s=s.sort_values(["signal","id"]).reset_index(drop=True)
    active=s[flag].to_numpy()
    ds=pd.Categorical(s.day,categories=dates).codes.astype("int64")
    args=(ds,s.signal.to_numpy(),s.end.to_numpy(),s.pnl.to_numpy())
    actual,counts=trade(*args,active,len(dates))
    strata=s.groupby([s.day,np.searchsorted(bins,s.remain)]).indices
    movable=[ix for ix in strata.values() if 0<active[ix].sum()<len(ix)]
    rng=np.random.default_rng(seed)
    res=[]
    for _ in range(1000):
        other=active.copy()
        for ix in movable:
            other[ix]=rng.permutation(active[ix])
        res.append(trade(*args,other,len(dates))[0])
    sim=np.stack(res)
    valid=np.isfinite(actual)&np.isfinite(sim).all(axis=0)
    d=pd.Series(actual[valid],index=np.array(dates)[valid])
    reason=pd.to_datetime(d.index)
    wk=(reason-pd.to_timedelta(reason.weekday,unit="D")).strftime("%Y-%m-%d")
    rand=pd.DataFrame(sim[:,valid].T,index=d.index)
    total=rand.sum()
    return dict(paired_days=valid.sum(),calendar_days=len(dates),shufflable=sum(map(len,movable)),
                swappable_groups=len(movable),proposals=len(s),admitted=active.sum(),
                actual=d.sum(),random_mean=total.mean(),random_p05=total.quantile(.05),random_p95=total.quantile(.95),
                share_random_at_least_actual=(total>=d.sum()-1e-8).mean(),actual_week_median=d.groupby(wk).sum().median(),
                random_week_median_mean=rand.groupby(wk).sum().median().mean())


def run():
    idir=OUT/"inputs"; ydir=OUT/"outcomes"; out=OUT/"results"
    out.mkdir(exist_ok=True)
    census=json.loads((idir/"contract_census.json").read_text())
    dates=sorted(x["date"] for x in census if x["matches_cache"] and x["source_condition"]=="available")
    s,thresholds,bins=forecast(pd.read_parquet(idir/"decisions.parquet"))
    (out/"frozen_thresholds.json").write_text(json.dumps(thresholds,indent=2))
    s[["id","geometry","distance_time"]].to_parquet(idir/"frozen_scores.parquet",index=False)
    s=s.merge(pd.read_parquet(ydir/"labels.parquet")[["id","returns"]],on="id",validate="one_to_one")
    for name,cut in thresholds.items():
        for freq,q in cut.items():
            s[name+"_"+freq]=s[name]>=q
    s["all"]=True
    s["wait"]=False
    deals=pd.read_parquet(ydir/"orders.parquet")
    joined=s.merge(deals.drop(columns=["day","bank"]),on="id",validate="one_to_many")
    weekly=[]; daily=[]; totals_rows=[]; controls=[]; reliability=[]; ledgers=[]
    for bank,f in s.groupby("bank"):
        for category,p in f.groupby(pd.cut(f.geometry,[-np.inf,thresholds["geometry"]["wide"],thresholds["geometry"]["strict"],np.inf],right=False),observed=True):
            reliability.append(dict(bank=bank,band=str(category),n=len(p),known=p.returns.count(),
                                    mean_estimate=p.geometry.mean(),physical=p.returns.mean(),brier=((p.geometry-p.returns)**2).mean()))
    for (bank,cap,gap),f in joined.groupby(["bank","cap","gap"]):
        plans=["all","geometry_wide","geometry_strict","distance_time_wide","distance_time_strict","wait"]
        for policy in plans:
            subset=f[f[policy]]
            ledger=account(subset)
            days=daily_results(ledger,dates)
            wk=weeks(days)
            tags=dict(bank=bank,cap=cap,gap=gap,policy=policy)
            desc=totals(days,wk,ledger)
            totals_rows.append(dict(**tags,admitted=len(subset),physical_known=subset.returns.count(),
                                    physical_return=subset.returns.mean(),physical_in_ledger=ledger.returns.mean(),**desc))
            weekly.append(wk.reset_index().assign(**tags))
            daily.append(days.reset_index().assign(**tags))
            if len(ledger):
                ledgers.append(ledger[["id","day","signal","side","kind","clock","geometry","end","pnl","status","returns"]].assign(**tags))
            if bank=="clock" and gap==0 and cap in (4,np.inf) and policy.startswith("geometry_"):
                controls.append(dict(**tags,**null_control(f,dates,bins,policy,804905)))
    pd.DataFrame(totals_rows).to_csv(out/"accounts.csv",index=False)
    pd.DataFrame(controls).to_csv(out/"admission_placebo.csv",index=False)
    pd.DataFrame(reliability).to_csv(out/"physical_calibration.csv",index=False)
    pd.concat(weekly).to_csv(out/"weekly.csv",index=False)
    pd.concat(daily).to_csv(out/"daily.csv",index=False)
    pd.concat(ledgers).to_parquet(out/"ledger.parquet",index=False)


if __name__=="__main__":
    run()
