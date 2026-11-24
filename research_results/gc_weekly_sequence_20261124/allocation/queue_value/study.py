"""A causal one-slot routing experiment on the original stream of rare proposals."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
import session_rule
from session_rule import evaluate, release


def trace_choices(times, until, start):
    selected=[]
    j=start
    while j<len(times):
        selected.append(j)
        j=max(j+1,int(times.searchsorted(until[j],"left")))
    return selected


def consequences(g):
    times=g.signal_ns.to_numpy();n=len(g)
    end=np.where(g.exit_ns.ge(0),g.exit_ns.to_numpy(),times+901_000_000_000)
    cash=g.forward.to_numpy(dtype=float)
    rows=[]
    for j in range(n):
        take=trace_choices(times,end,j);skip=trace_choices(times,end,j+1)
        common=set(take).intersection(skip)
        join=min(common) if common else n
        plus=np.array([k for k in take if k<join],dtype=int)
        minus=np.array([k for k in skip if k<join],dtype=int)
        advantage=cash[plus].sum()-cash[minus].sum()
        if np.isfinite(cash[take]).all() and np.isfinite(cash[skip]).all():
            np.testing.assert_allclose(advantage,cash[take].sum()-cash[skip].sum(),atol=1e-9)
        competing=float(j+1<n and times[j+1]<end[j]) if g.exit_ns.iat[j]>=0 else np.nan
        rows.append(dict(origin_id=g.origin_id.iat[j],advantage=advantage,
                         blocked_value=cash[j]-advantage,closing_cash=cash[j],competing=competing,
                         own_divergent=len(plus),other_divergent=len(minus),
                         last_required_ns=max([end[k] for k in [*plus,*minus]]+
                         [times[join] if join<n else end[-1]])))
    return pd.DataFrame(rows)


def bank():
    d=session_rule.data()
    q=pd.concat([consequences(z) for _,z in d.groupby("fold_id")],ignore_index=True)
    q.to_parquet(HERE/"targets.parquet",index=False)
    d=d.merge(q,on="origin_id",validate="one_to_one")
    sc=json.loads((RUN/"data/schema.json").read_text())["static_names"]
    take=["x_run_seconds","x_speed","x_prior_run_seconds","x_today_range","x_nearest_hist_ahead","x_nearest_hist_behind"]
    with np.load(RUN/"data/arrays.npz") as a:
        lookup=pd.DataFrame(a["static"][:,[sc.index(n) for n in take]],index=a["origin_id"],columns=take)
    d=d.join(lookup,on="origin_id",validate="one_to_one")
    m=pd.read_parquet(RUN/"mamba/predictions.parquet",columns=["variant","origin_id","p_break"],
                      filters=[("variant","=","mamba_core")]).set_index("origin_id")
    d["risk"]=m.loc[d.origin_id,"p_break"].to_numpy()
    assert d.risk.notna().all()
    seq=d.signal_ns.to_numpy()
    # Exclude simultaneous peers from arrival history.
    left=np.searchsorted(seq,seq,"left")
    d["arrived_5"]=left-np.searchsorted(seq,seq-300_000_000_000,"left")
    d["arrived_15"]=left-np.searchsorted(seq,seq-900_000_000_000,"left")
    d["confidence"]=(d.p_follow-.5).abs()
    d["session_phase"]=d.phase.map({"NY open":1,"NY close":2,"London open":3,"asia":4,"london":5,
                                 "america":6,"london_america":7}).fillna(0)
    hour=pd.to_datetime(seq,unit="ns",utc=True).tz_convert("America/New_York").hour
    d["hour_sin"]=np.sin(hour*2*np.pi/24);d["hour_cos"]=np.cos(hour*2*np.pi/24)
    return d,["confidence","scale","act","side","x_spread","x_contracts_per_dollar","x_effort_change",
               "o_day_vwap_dist","session_phase","hour_sin","hour_cos","arrived_5","arrived_15",*take]


def train(d,fields):
    all_weeks=[]
    opts=dict(max_iter=40,max_leaf_nodes=5,min_samples_leaf=24,learning_rate=.07,
              early_stopping=False,l2_regularization=5.,random_state=20261124)
    for week,now in d.groupby("fold_id"):
        old=d[(d.fold_id<week)&(d.last_required_ns<now.signal_ns.min())]
        assert not len(old) or old.last_required_ns.max()<now.signal_ns.min()
        out=now[["origin_id","fold_id","confidence","competing"]].copy()
        for mode,cols in [("static",fields),("risk",[*fields,"risk"])]:
            for target in ["closing_cash","advantage","competing"]:
                train=old[old[target].notna()]
                if len(train)<70:
                    out[target+"_"+mode]=np.nan
                    continue
                if target=="competing":
                    model=HistGradientBoostingClassifier(**opts).fit(train[cols],train[target])
                    pred=model.predict_proba(now[cols])[:,1]
                else:
                    model=HistGradientBoostingRegressor(**opts).fit(train[cols],train[target].clip(-20,20))
                    pred=model.predict(now[cols])
                out[target+"_"+mode]=pred
        all_weeks.append(out)
    return pd.concat(all_weeks,ignore_index=True)


def gate(d,score,coverage):
    out=np.ones(len(d),bool)
    for week,now in d.groupby("fold_id"):
        if week<4:
            continue
        old=d[d.fold_id.between(max(week-8,0),week-1)][score].dropna()
        if len(old)>=50:
            out[now.index]=now[score].ge(old.quantile(1-coverage))
    return out


def run_account(d,allowed):
    taken=release.queue(d.signal_ns.to_numpy(),d.exit_ns.to_numpy(),np.where(allowed,d.act,0))
    z=d[taken]
    return z,z.groupby("fold_id").forward.sum().reindex(range(44),fill_value=0.)


def main():
    d,fields=bank()
    with threadpool_limits(1):
        predictions=train(d,fields)
    predictions.to_parquet(HERE/"predictions.parquet",index=False)
    d=d.merge(predictions.drop(columns=["fold_id","confidence","competing"]),on="origin_id",validate="one_to_one")
    known=d[d.competing.notna() & d.competing_static.notna() & d.competing_risk.notna() & d.fold_id.ge(4)].copy()
    rates=[]
    for mode in ["static","risk"]:
        p=known["competing_"+mode].to_numpy();y=known.competing.to_numpy()
        rates.append(dict(mode=mode,n=len(y),frequency=y.mean(),auc=roc_auc_score(y,p),brier=np.mean((p-y)**2)))
    known["brier_improvement"]=(known.competing_static-known.competing)**2-(known.competing_risk-known.competing)**2
    diff=known.groupby("fold_id").brier_improvement.mean()
    lo,hi=evaluate.ci(diff)
    pd.DataFrame(rates).assign(delta_week_brier=diff.mean(),lo=lo/len(diff),hi=hi/len(diff)).to_csv(HERE/"competition.csv",index=False)
    records=[];weeks=[];all_runs={}
    gates={"always":np.ones(len(d),bool)}
    for level in [.8,.5]:
        for name in ["confidence","closing_cash_static","closing_cash_risk","advantage_static","advantage_risk"]:
            gates[f"{name}_{int(level*100)}"]=gate(d,name,level)
    base,base_weeks=run_account(d,gates["always"])
    assert len(base)==1979 and base.forward.count()==1924 and np.isclose(base.forward.sum(),82.5)
    for name,allowed in gates.items():
        trades,w=run_account(d,allowed)
        removed=base[~base.origin_id.isin(trades.origin_id)].forward
        new=trades[~trades.origin_id.isin(base.origin_id)].forward
        np.testing.assert_allclose(w.sum()-base_weeks.sum(),new.sum()-removed.sum(),atol=1e-8)
        lo,hi=evaluate.ci(w-base_weeks)
        records.append(dict(rule=name,proposed=allowed.sum(),executed=len(trades),known=trades.forward.count(),
                           unknown=trades.forward.isna().sum(),net=w.sum(),delta=w.sum()-base_weeks.sum(),lo=lo,hi=hi,
                           saved_old_losses=-removed[removed<0].sum(),lost_old_wins=removed[removed>0].sum(),
                           new_wins=new[new>0].sum(),new_losses=-new[new<0].sum()))
        weeks.append(w.rename("cash").to_frame().assign(rule=name));all_runs[name]=w
    pairs=[]
    for pct in (80,50):
        for name in ["closing_cash","advantage"]:
            diff=all_runs[f"{name}_risk_{pct}"]-all_runs[f"{name}_static_{pct}"]
            lo,hi=evaluate.ci(diff);pairs.append(dict(coverage=pct,comparison=name+"_with_risk",delta=diff.sum(),lo=lo,hi=hi))
        for name in ["static","risk"]:
            diff=all_runs[f"advantage_{name}_{pct}"]-all_runs[f"closing_cash_{name}_{pct}"]
            lo,hi=evaluate.ci(diff);pairs.append(dict(coverage=pct,comparison=name+"_routing_target",delta=diff.sum(),lo=lo,hi=hi))
    pd.DataFrame(records).to_csv(HERE/"accounts.csv",index=False)
    pd.DataFrame(pairs).to_csv(HERE/"pairs.csv",index=False)
    pd.concat(weeks).to_csv(HERE/"weekly.csv")
    print(pd.DataFrame(records)[["rule","proposed","known","net","delta","lo","hi"]].round(2).to_string(index=False))


if __name__=="__main__":
    main()
