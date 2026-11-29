"""Keep one pair working and decompose completed cycles and liquidated residuals."""
import numpy as np
import pandas as pd
from .dataset import OUT
from .macro_compute import calendar
from .evaluate import select_account,weekly_view
from .poi_quote_risk_accounts import play
from .poi_quote_risk_fit import FLOOR


def random_gates(g,dates):
    rng=np.random.default_rng(119284)
    rows=[]
    groups=g.sort_values(["day","signal","id"]).groupby("day")
    for day in dates:
        v=groups.get_group(day) if day in groups.groups else g.iloc[0:0]
        accepted=v.score.gt(v.gate).sum()
        eligible=np.flatnonzero(v.score.notna().to_numpy())
        for draw in range(100):
            remove=np.ones(len(v),bool)
            if accepted:remove[rng.choice(eligible,size=accepted,replace=False)]=False
            cash,setup=play(v.signal.to_numpy(),v.pnlX.to_numpy(),v.endX.to_numpy(),remove)
            rows.append(dict(day=day,draw=draw,cash=cash,setup=setup,admitted=accepted))
    return pd.DataFrame(rows)


def run():
    f=pd.read_parquet(OUT/"poi_range_pairs.parquet")
    cal=calendar().query("day>=@FLOOR").set_index("day")
    all_ledger=[];all_days=[];summary=[];randoms=[]
    for (stage,horizon),part in f.groupby(["stage","horizon"]):
        daily={};ledger={};setups={}
        for method,g in part.groupby("method"):
            for gate,use in [("all",g),("both_q75",g[g.score.gt(g.gate)])]:
                taken,days=select_account(use,cal.index,"X")
                taken=taken.merge(g[["id","status","entry","opening","closing","expiry","side","endX"]],
                                  on="id",validate="one_to_one")
                key=(method,gate)
                daily[key]=days;ledger[key]=taken;setups[key]=use
                meta=dict(stage=stage,horizon=horizon,method=method,gate=gate)
                all_ledger.append(taken.assign(**meta))
                all_days.append(days.reset_index().assign(**meta))
            if horizon=="landmark":
                random_table=random_gates(g,cal.index)
                for split,dates in [("all",cal),*list(cal.groupby("split"))]:
                    rnd=random_table[random_table.day.isin(dates.index)]
                    wide=rnd.pivot(index="day",columns="draw",values="cash")
                    actual=daily[(method,"both_q75")].loc[dates.index]
                    valid=wide.notna().all(1) & actual.cash.notna()
                    rep=wide.loc[valid].sum()
                    net=actual.loc[valid,"cash"].sum()
                    randoms.append(dict(stage=stage,method=method,split=split,common=valid.sum(),net=net,
                        p05=rep.quantile(.05),median=rep.median(),p95=rep.quantile(.95),
                        equal_better=(rep>=net-1e-8).sum()))
        full=pd.concat([d.cash.rename(key) for key,d in daily.items()],axis=1)
        for split,dates in [("all",cal),*list(cal.groupby("split"))]:
            common=full.loc[dates.index].dropna().index
            for (method,gate),d in daily.items():
                days=d.loc[dates.index]
                l=ledger[(method,gate)]
                entered=l[l.day.isin(dates.index)]
                paired=entered[entered.day.isin(common)]
                cases=setups[(method,gate)]
                complete=paired[paired.status.eq(2)].cash
                residual=paired[paired.status.eq(1)].cash
                np.testing.assert_allclose(complete.sum()+residual.sum(),days.loc[common,"cash"].sum(),atol=1e-7)
                w=weekly_view(days.assign(cash=days.cash.where(days.index.isin(common))))
                known=w[w.full_calendar].dropna(subset=["cash"])
                active=entered[entered.entry.ge(0)].groupby("day").size().reindex(dates.index,fill_value=0)
                summary.append(dict(stage=stage,horizon=horizon,method=method,gate=gate,split=split,
                    calendar=len(dates),own_known=days.cash.count(),own_known_net=days.cash.sum(),
                    common=len(common),common_net=days.loc[common,"cash"].sum(),proposals=cases.day.isin(dates.index).sum(),
                    working_pairs=len(entered),unknown=entered.status.lt(0).sum(),empty=entered.status.eq(0).sum(),
                    any_fills=int(entered.entry.ge(0).sum()),one_leg=int(entered.status.eq(1).sum()),
                    complete=int(entered.status.eq(2).sum()),median_daily_filled_pairs=active.median(),
                    filled_days=active.gt(0).sum(),multi_filled_days=active.ge(2).sum(),
                    completed_common=len(complete),cycle_net=complete.sum(),cycle_mean=complete.mean(),
                    residual_common=len(residual),residual_net=residual.sum(),residual_mean=residual.mean(),
                    residual_median=residual.median(),residual_min=residual.min(),
                    residual_p05=residual.quantile(.05),residual_p95=residual.quantile(.95),
                    weeks=len(known),positive_weeks=known.cash.gt(1e-8).sum(),
                    weekly_median=known.cash.median(),weekly_worst=known.cash.min(),
                    days_positive=days.loc[common,"cash"].gt(1e-8).sum()))
    pd.concat(all_ledger,ignore_index=True).to_parquet(OUT/"poi_range_ledger.parquet",index=False)
    pd.concat(all_days,ignore_index=True).to_parquet(OUT/"poi_range_days.parquet",index=False)
    pd.DataFrame(summary).to_csv(OUT/"poi_range_accounts.csv",index=False)
    pd.DataFrame(randoms).to_csv(OUT/"poi_range_random.csv",index=False)


if __name__=="__main__":run()
