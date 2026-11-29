"""Matched stop study using adverse travel of routes that reached their destination.

Train this conditional teacher only on matured successes; apply its predicted budget
to every selected live-time route, including all failures and censored paths.
"""
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .learn import KEY,groups,split,reg,interval,pin
from .paths import trace
from .prepare import OUT,ROOT,NS,catalog


def main():
    routes = pd.read_parquet(OUT/"routes.parquet")
    paths = pd.read_parquet(OUT/"paths.parquet").query("h==60")
    f = routes.merge(paths,on=KEY,validate="one_to_one")
    tr,cal,te = split(f)
    success = f.touch.eq(1)
    cols = groups(routes)["full"]
    fit = reg(.8).fit(f.loc[tr&success,cols],f.pre_mae[tr&success])
    shift = np.quantile(f.pre_mae[cal&success]-fit.predict(f.loc[cal&success,cols]),.8)
    f["hit_q80"] = np.maximum(0,fit.predict(f[cols])+shift)
    fixed = f.pre_mae[cal&success].quantile(.8)
    o = f[te&success]
    diff = pin(o.pre_mae,o.hit_q80,.8)-pin(o.pre_mae,fixed,.8)
    lo,hi = interval(diff,o.date)
    pd.DataFrame([dict(train=(tr&success).sum(),cal=(cal&success).sum(),test=len(o),
                       constant=fixed,actual_q80=o.pre_mae.quantile(.8),coverage=(o.pre_mae<=o.hit_q80).mean(),
                       delta_pinball=diff.mean(),ci_lo=lo,ci_hi=hi)]).to_csv(OUT/"winner_risk.csv",index=False)
    forecast = pd.read_parquet(OUT/"risk_predictions.parquet")[KEY+["mfe50"]]
    held = f[te & f.touch.notna()].merge(forecast,on=KEY,validate="one_to_one")
    held["room_covered"] = held.mfe50>=held.g_reward
    held["risk_covered"] = held.hit_q80<=2*held.g_risk
    held["within_2R"] = held.touch.eq(1)&(held.pre_mae<=2*held.g_risk)
    held.groupby(["room_covered","risk_covered"]).agg(
        n=("side","size"),days=("date","nunique"),hit=("touch","mean"),within_2R=("within_2R","mean"),
        room=("g_reward","median"),budget_2R=("g_risk",lambda v:2*v.median())
    ).reset_index().to_csv(OUT/"route_feasibility.csv",index=False)
    ranks = dict(model_mfe_to_room=held.mfe50/held.g_reward,prior_range_to_room=held.g_range60/held.g_reward,
                 distance_only=-held.g_reward)
    pd.DataFrame([dict(score=k,auc_reach=roc_auc_score(held.touch,v)) for k,v in ranks.items()]).to_csv(
        OUT/"route_reach.csv",index=False)
    joblib.dump(dict(model=fit,columns=cols,shift=shift),OUT/"winner_risk.joblib",compress=3)
    decisions = pd.read_parquet(OUT/"decisions.parquet").query("policy=='joint_favorable'")
    selected = decisions[KEY].merge(f,on=KEY,validate="one_to_one")
    source = {r["date"]:r for r in catalog()}
    trades = []
    for day,grp in selected.groupby("date"):
        market = ROOT/"market"/source[day]["key"]/"quotes.parquet"
        for r in grp.itertuples():
            # A 2:1 planned reward/risk must allow at least the ordinary zone invalidation.
            cap = r.g_reward/2
            if cap<r.g_risk:
                continue
            columns = ["available_ns","bid_nano","ask_nano","valid","epoch"]
            qs = pq.read_table(market,columns=columns,filters=[("available_ns",">=",r.decision_ns-16*NS),
                                       ("available_ns","<=",r.decision_ns+3602*NS)]).to_pandas()
            # Same native-tie integrity and support convention as the main replay.
            q = qs.drop_duplicates("available_ns",keep="last")
            if len(q)!=len(qs):
                tie_ok = qs.assign(ok=qs.valid & (qs.bid_nano>0)&(qs.ask_nano>qs.bid_nano)).groupby("available_ns")
                supported = tie_ok.ok.all() & tie_ok.epoch.nunique().eq(1)
                q = q.copy()
                q["valid"] = supported.loc[q.available_ns].to_numpy()
            ts = q.available_ns.to_numpy()
            start = ts.searchsorted(r.decision_ns,side="right")-1
            if start<0:
                raise ValueError("Missing decision quote")
            b,a = q.bid_nano.to_numpy()/NS,q.ask_nano.to_numpy()/NS
            valid = q.valid.to_numpy()&(q.epoch.to_numpy()==q.epoch.iat[start])&(b>0)&(a>b)
            bad = np.flatnonzero(~valid[start+1:]|(np.diff(ts[start:])>15*NS))
            end = start+1+bad[0] if len(bad) else len(ts)
            t,bb,aa = ts[start:end],b[start:end],a[start:end]
            changes = np.r_[0,np.flatnonzero((np.diff(bb)!=0)|(np.diff(aa)!=0))+1]
            ref = r.ask if r.side==1 else r.bid
            cases = dict(structural=r.g_risk,always_double=2*r.g_risk,half_room=cap,
                         constant_capped=np.clip(fixed,r.g_risk,cap),forecast_capped=np.clip(r.hit_q80,r.g_risk,cap))
            for name,budget in cases.items():
                stop = ref-r.side*budget
                outcome = trace(t,bb,aa,r.decision_ns,r.side,r.take,stop,stop,3600,changes)
                cash = outcome["base_cash"]
                if name in ("structural","always_double"):
                    expected = r.base_cash if name=="structural" else r.wide_cash
                    np.testing.assert_allclose(cash,expected,atol=1e-8,equal_nan=True)
                trades.append(dict(date=day,decision_ns=r.decision_ns,side=r.side,rule=name,
                                   risk=budget,forecast=r.hit_q80,cap=cap,floor=r.g_risk,
                                   cash=cash,R=cash/budget,kind=outcome["base_kind"]))
    a = pd.DataFrame(trades)
    a.to_parquet(OUT/"stop_budget_trades.parquet",index=False)
    table = []
    bench = a[a.rule=="forecast_capped"].set_index("decision_ns")
    for rule,u in a.groupby("rule"):
        z = u.set_index("decision_ns")
        delta = bench.R-z.R
        lo,hi = interval(delta,z.date.to_numpy())
        table.append(dict(rule=rule,chosen=len(selected),eligible=len(z),known=z.cash.count(),cash=z.cash.sum(),
                          sum_R=z.R.sum(),risk_median=z.risk.median(),wins=(z.kind=="target").sum(),
                          on_cap=np.isclose(z.risk,z.cap).sum(),on_floor=np.isclose(z.risk,z.floor).sum(),
                          paired_known=delta.count(),forecast_minus_rule_R=delta.sum(),
                          paired_mean_ci_lo=lo,paired_mean_ci_hi=hi))
    pd.DataFrame(table).to_csv(OUT/"stop_budget.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
