"""Attribute a waiting policy's P&L change to fills vs transitions driven by its new cash."""
import numpy as np
import pandas as pd

from .close_wait import OUT,RULES,market,unchanged_orders
from .market import DEST


def run():
    market_book=market()
    columns=["available_ms","week","day"]
    clock=market_book[market_book.wait_rule.eq("fixed_0")][columns]
    ref=pd.read_csv(DEST/"fixed_daily.csv").query("model=='enriched_adaptive'")
    sample=set(ref.loc[ref.spot_rt_0.notna(),"day"])
    records=[]
    for path in sorted((OUT/"models").glob("*/daily.csv")):
        model=path.parent.name
        actual=pd.read_csv(path)
        moves=pd.read_parquet(path.with_name("actions.parquet")).sort_values("available_ms")
        for (anchor,rule),p in moves.groupby(["anchor","rule"]):
            fixed=p[p.wait_rule.eq("fixed_0")][["available_ms","position"]].merge(clock,on="available_ms",validate="one_to_one")
            known=fixed.groupby("day").position.apply(lambda z:(z!=9).all() and z.iat[-1]==0)
            fixed["previous_position"]=fixed.groupby("day").position.shift(fill_value=0)
            safe=fixed[fixed.day.isin(known.index[known])]
            prices=unchanged_orders(model,safe,market_book).rename(columns={"net":"repriced"})
            # unchanged_orders left-joins the original clocks; preserve days that carried no support.
            prices.loc[~prices.day.isin(known.index[known]),"repriced"]=np.nan
            if anchor=="spell_10000":
                prices=prices.sort_values("day")
                spell=prices.day.ge("2026-08-31")
                unsupported=prices.repriced.isna().groupby([prices.wait_rule,spell]).cummax()
                prices.loc[unsupported,"repriced"]=np.nan
            money=actual[actual.anchor.eq(anchor)&actual.rule.eq(rule)][["day","week","wait_rule","net"]]
            baseline=money[money.wait_rule.eq("fixed_0")][["day","net"]].rename(columns={"net":"baseline"})
            money=money.merge(baseline,on="day",validate="many_to_one").merge(prices[["day","wait_rule","repriced"]],
                on=["wait_rule","day"],validate="one_to_one",how="left")
            base_rows=money[money.wait_rule.eq("fixed_0")]
            np.testing.assert_allclose(base_rows.net,base_rows.repriced,rtol=0,atol=1e-6,equal_nan=True)
            aligned=p.merge(fixed[["available_ms","position"]],on="available_ms",suffixes=("","_old"),validate="many_to_one")
            aligned["compared"]=aligned.position.ne(9)&aligned.position_old.ne(9)
            aligned["changed"]=aligned.compared&aligned.position.ne(aligned.position_old)
            counts=aligned.groupby(["wait_rule","day"]).agg(comparable=("compared","sum"),changed=("changed","sum")).reset_index()
            money=money.merge(counts,on=["day","wait_rule"],validate="one_to_one")
            money["model"]=model
            money["anchor"]=anchor
            money["rule"]=rule
            records.append(money)
    daily=pd.concat(records,ignore_index=True)
    daily.to_csv(OUT/"cash_attribution_daily.csv",index=False)
    summary=[]
    for key,g in daily.groupby(["model","anchor","rule","wait_rule"]):
        for label,sub in (("all20",g),("common16",g[g.day.isin(sample)])):
            q=sub.dropna(subset=["net","repriced","baseline"])
            sum0=q.baseline.sum(min_count=1);sum1=q.repriced.sum(min_count=1);sum2=q.net.sum(min_count=1)
            summary.append(dict(zip(["model","anchor","rule","wait"],key))|dict(scope=label,known=len(q),
                baseline=sum0,repriced=sum1,updated=sum2,fill_effect=sum1-sum0,reselection_effect=sum2-sum1,
                total_effect=sum2-sum0,matched_clocks=q.comparable.sum(),different_positions=q.changed.sum()))
    pd.DataFrame(summary).to_csv(OUT/"cash_attribution.csv",index=False)


if __name__=="__main__":run()
