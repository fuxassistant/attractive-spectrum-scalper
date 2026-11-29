"""Rebuild mixed first/repeat one-position accounts with equal daily within-rank random exclusions."""
import numpy as np
import pandas as pd
from .dataset import OUT
from .evaluate import select_account,weekly_view
from .macro_compute import calendar
from .poi_quote_risk_accounts import play
from .poi_quote_risk_fit import FLOOR


def distributions(data,scope):
    return {"first":data.n.eq(1),"up_to_two":data.n.le(2),"up_to_three":data.n.le(3),
            "all":data.n.ge(1),"repeat_only":data.n.gt(1)}[scope]


def null_days(data,dates,entry):
    rows=[]
    v=data if entry=="mechanical" else data[data.gru_admit]
    groups=v.sort_values(["day","signal","id"],kind="stable").groupby("day")
    rng=np.random.default_rng(64721 if entry=="mechanical" else 64722)
    for day in dates:
        g=groups.get_group(day).reset_index(drop=True) if day in groups.groups else v.iloc[0:0]
        signal=g.signal.to_numpy();p=g.pnl4.to_numpy();end=g.end4.to_numpy(dtype=np.int64)
        rejected=g.risk.gt(g.daily_limit).to_numpy()
        buckets=np.minimum(g.n.to_numpy(),4)
        pool=[]
        for bucket in set(buckets):
            known=np.flatnonzero((buckets==bucket)&g.risk.notna().to_numpy())
            pool.append((known,int(rejected[known].sum())))
        for rep in range(100):
            removed=np.zeros(len(g),dtype=bool)
            for indices,amount in pool:
                if amount:removed[rng.choice(indices,size=amount,replace=False)]=True
            assert removed.sum()==rejected.sum()
            cash,n=play(signal,p,end,removed)
            rows.append(dict(day=day,entry=entry,draw=rep,cash=cash,orders=n,veto=int(removed.sum())))
    return rows


def run():
    f=pd.read_parquet(OUT/"poi_repeat_scored.parquet")
    cal=calendar().query("day >= @FLOOR").set_index("day")
    states=[];ledgers=[];controls=[]
    for entry,chosen in [("mechanical",f),("gru",f[f.gru_admit])]:
        for scope in ["first","up_to_two","up_to_three","all","repeat_only"]:
            z=chosen[distributions(chosen,scope)]
            for rule,removed in [("none",np.zeros(len(z),bool)),("fixed",z.risk.gt(z.fixed_limit)),
                                 ("daily20",z.risk.gt(z.daily_limit))]:
                accepted=z[~removed]
                rows,days=select_account(accepted,cal.index)
                rows=rows.merge(z[["id","n","origin"]],on="id",validate="one_to_one")
                key=dict(entry=entry,scope=scope,rule=rule)
                candidates=z.groupby("day").size().reindex(cal.index,fill_value=0)
                days["candidates"]=candidates
                days["blocked"]=z.loc[removed].groupby("day").size().reindex(cal.index,fill_value=0)
                for field,series in [("first_orders",rows[rows.n.eq(1)].groupby("day").size()),
                    ("repeat_orders",rows[rows.n.gt(1)].groupby("day").size()),
                    ("distinct_zones",rows.groupby("day").origin.nunique())]:
                    days[field]=series.reindex(cal.index,fill_value=0)
                days["split"]=cal.split
                states.append(days.reset_index().assign(**key))
                ledgers.append(rows.assign(**key))
        controls.extend(null_days(f,cal.index,entry))
    history=pd.concat(states,ignore_index=True)
    ledger=pd.concat(ledgers,ignore_index=True)
    rnd=pd.DataFrame(controls)
    history.to_parquet(OUT/"poi_repeat_account_days.parquet",index=False)
    ledger.to_parquet(OUT/"poi_repeat_ledger.parquet",index=False)
    rnd.to_parquet(OUT/"poi_repeat_random_days.parquet",index=False)
    reports=[];null_results=[];weekly=[]
    for split,d in [("all",cal),*list(cal.groupby("split"))]:
        z=history[history.day.isin(d.index)]
        wide=z.pivot(index="day",columns=["entry","scope","rule"],values="cash")
        common=wide.notna().all(1)
        for (entry,scope,rule),g in z.groupby(["entry","scope","rule"]):
            daily=g.set_index("day").loc[wide.index]
            cash=daily.cash
            base=wide[(entry,scope,"none")]
            pair=cash.notna()&base.notna()
            first=wide[(entry,"first","none")]
            w=weekly_view(pd.DataFrame(dict(cash=cash.where(common),orders=daily.orders)))
            full=w[w.full_calendar].dropna(subset=["cash"])
            for period,row in w.iterrows():
                weekly.append(dict(entry=entry,scope=scope,rule=rule,split=split,week=str(period),**row.to_dict()))
            reports.append(dict(entry=entry,scope=scope,rule=rule,split=split,calendar_days=len(wide),
                common_days=common.sum(),own_known=cash.notna().sum(),known_own_cash=cash.sum(),
                common_net=cash[common].sum(),common_gain_vs_same=(cash[common]-base[common]).sum(),
                common_gain_vs_first_no_gate=(cash[common]-first[common]).sum(),
                paired_days=pair.sum(),paired_gain=(cash[pair]-base[pair]).sum(),candidates=daily.candidates.sum(),
                blocked=daily.blocked.sum(),orders=daily.orders.sum(),median_daily_orders=daily.orders.median(),
                active_days=daily.orders.gt(0).sum(),days_ge_2=daily.orders.ge(2).sum(),
                orders_first=daily.first_orders.sum(),orders_repeat=daily.repeat_orders.sum(),
                mean_distinct_zones=daily.distinct_zones.mean(),strict_weeks=len(full),
                positive_weeks=full.cash.gt(1e-8).sum(),week_median=full.cash.median(),
                weekly_p10=full.cash.quantile(.1),worst_week=full.cash.min()))
        for entry,v in rnd[rnd.day.isin(d.index)].groupby("entry"):
            random=v.pivot(index="day",columns="draw",values="cash")
            daily=z[(z.entry==entry)&(z.scope=="all")].pivot(index="day",columns="rule",values="cash")
            sizes=z[(z.entry==entry)&(z.scope=="all")].pivot(index="day",columns="rule",values="orders")
            valid=daily[["daily20","none"]].notna().all(1)&random.notna().all(1)
            order_counts=v.pivot(index="day",columns="draw",values="orders")
            draws=[]
            for rep in range(100):
                q=random[rep].where(valid)
                weekly_null=weekly_view(pd.DataFrame(dict(cash=q,orders=order_counts[rep])))
                known=weekly_null[weekly_null.full_calendar].cash.dropna()
                draws.append(((q-daily.none).sum(),known.median(),order_counts[rep].sum()))
            observed=daily.daily20.where(valid)
            weeks=weekly_view(pd.DataFrame(dict(cash=observed,orders=sizes.daily20)))
            vals=[(observed-daily.none).sum(),weeks[weeks.full_calendar].cash.dropna().median(),sizes.daily20.sum()]
            for j,metric in enumerate(["gain","median_week","orders"]):
                rand=np.array(draws)[:,j]
                null_results.append(dict(entry=entry,split=split,metric=metric,matched_days=valid.sum(),
                    actual=vals[j],p05=np.nanquantile(rand,.05),median=np.nanmedian(rand),
                    p95=np.nanquantile(rand,.95),equal_better=int(np.sum(rand>=vals[j]-1.e-8))))
    pd.DataFrame(reports).to_csv(OUT/"poi_repeat_accounts.csv",index=False)
    pd.DataFrame(null_results).to_csv(OUT/"poi_repeat_nulls.csv",index=False)
    pd.DataFrame(weekly).to_csv(OUT/"poi_repeat_weeks.csv",index=False)
    for rule,stored in [("none","poi_quote_risk"),("fixed","poi_quote_risk"),("daily20","poi_quote_risk_daily_rank20")]:
        a=history[(history.entry=="mechanical")&(history.scope=="first")&(history.rule==rule)].set_index("day").sort_index()
        b=pd.read_parquet(OUT/(stored+"_account_days.parquet"))
        b=b[(b.system=="initial_return")&b.arm.eq("baseline" if rule=="none" else "risk_veto")].set_index("day").sort_index()
        np.testing.assert_allclose(a.cash,b.cash,atol=1e-7,equal_nan=True)
        np.testing.assert_array_equal(a.orders,b.orders)


if __name__=="__main__":run()
