"""Strict replication and paired week/day evaluation of adaptive GC geometry."""
import json

import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.build import catalog
from experiments.adaptive_poi_route.learn import daily_results
from experiments.poi_reversal_cost.build import OUT as OLD
from experiments.poi_reversal_cost.report import account
from .evaluate import forecast,totals,weeks
from .gc_scale import DEST
from .source import OUT


def data():
    def ingest(name):return pd.concat([pd.read_parquet(p) for p in sorted((DEST/"days").glob("*."+name+".parquet"))],ignore_index=True)
    return ingest("signals"),ingest("orders"),ingest("slots")


def parity(f,r):
    frozen=pd.read_parquet(OLD/"signals.parquet").query("radius==4 and mode=='turn2'")
    new=pd.read_parquet(OUT/"inputs/decisions.parquet").merge(pd.read_parquet(OUT/"outcomes/labels.parquet")[["id","returns"]],on="id")
    actual=f[f.scale=="dollars"].set_index("id").sort_index()
    expected=pd.concat([frozen,new]).set_index("id").sort_index()
    assert actual.index.equals(expected.index)
    for col in ["signal","side","peak","remain","minutes","returns","spread"]:
        np.testing.assert_allclose(actual[col],expected[col],atol=1e-8,rtol=0,equal_nan=True)
    for col in ["day","kind","clock","bank"]:assert actual[col].equals(expected[col]),col
    old_cash=pd.read_parquet(OLD/"contact_orders.parquet").query("radius==4 and mode=='turn2' and (cap==4 or cap>1e8)")
    new_cash=pd.read_parquet(OUT/"outcomes/orders.parquet").query("bank=='clock' and gap==0 and (cap==4 or cap>1e8)")
    expected_cash=pd.concat([old_cash,new_cash],ignore_index=True)
    expected_cash["policy_stop"]=np.where(np.isfinite(expected_cash.cap),"usd4","clock")
    expected_cash=expected_cash.set_index(["id","policy_stop"]).sort_index()
    orders=r[r.scale.eq("dollars")&r.policy_stop.isin(["usd4","clock"])&r.id.isin(expected.index[expected.bank.eq("clock")])]
    orders=orders.set_index(["id","policy_stop"]).sort_index()
    assert orders.index.equals(expected_cash.index)
    for a,b in [("pnl","pnl"),("end","end"),("outcome","status")]:
        np.testing.assert_allclose(orders[a],expected_cash[b],rtol=0.,atol=1e-8,equal_nan=True)
    return dict(original_signals=len(expected),original_clock_cash_rows=len(expected_cash),days=actual.day.nunique())


def period(s):
    return np.select([s<"2026-04-01",s<"2026-06-01",s<"2026-09-02"],["train","cal","test"],default="september")


def run():
    f,r,slots=data()
    census=json.loads((OUT/"inputs/contract_census.json").read_text())
    dates_list=sorted(set(catalog())|{p["date"] for p in census if p["matches_cache"] and p["source_condition"]=="available"})
    assert slots.day.nunique()==len(dates_list)
    assert f.set_index(["id","scale"]).index.is_unique and r.set_index(["id","scale","policy_stop"]).index.is_unique
    evidence=parity(f,r)
    (DEST/"replication.json").write_text(json.dumps(evidence,indent=2))
    f,limits,_=forecast(f)
    for name,cut in limits["geometry"].items():f[name]=f.geometry>=cut
    f["all"]=True;f["period"]=period(f.day)
    f.to_parquet(DEST/"scores.parquet",index=False,compression="zstd")
    f=f[f.available_vol>0].merge(r,on=["id","scale"],validate="one_to_many")
    rows=[];daily=[];weekly=[];comps=[];ledgers=[]
    for (stage,bank,scale,exit_name),g in f.groupby(["period","bank","scale","policy_stop"]):
        dates=np.asarray(dates_list)[period(np.asarray(dates_list))==stage]
        for plan in ["all","wide","strict"]:
            mask=g[plan]
            p=g[mask]
            led=account(p)
            d=daily_results(led,dates)
            w=weeks(d)
            tags=dict(period=stage,bank=bank,scale=scale,policy_stop=exit_name,plan=plan)
            rows.append(dict(**tags,n=len(p),geometry_rate=p.returns.mean(),geometry_known=p.returns.count(),
                             known_fills=led.pnl.count(),wins=led.pnl.gt(0).sum(),winrate=led.pnl.gt(0).sum()/max(1,led.pnl.count()),
                             expected_remain_usd=(p.remain*p.unit).median(),typical_unit=p.unit.median(),
                             cap_usd=4.*p.unit.median() if exit_name=="units4" else (4. if exit_name=="usd4" else np.inf),
                             **totals(d,w,led)))
            daily.append(d.reset_index().assign(**tags));weekly.append(w.reset_index().assign(**tags))
            ledgers.append(led[["id","day","signal","side","returns","pnl","outcome","end","mae","unit","remain","spread"]].assign(**tags))
            for (ret,how),sub in led.groupby([led.returns.fillna(-1),led.outcome]):
                comps.append(dict(**tags,returns=ret,exit_status=how,n=len(sub),known=sub.pnl.count(),
                                  pnl=sub.pnl.sum(min_count=1),mae_median=sub.mae.median(),mae_max=sub.mae.max()))
    stats=pd.DataFrame(rows)
    w=pd.concat(weekly);dd=pd.concat(daily)
    pairs=[]
    for (stage,bank,cap,plan),g in w.groupby(["period","bank","policy_stop","plan"]):
        dataw=g.pivot(index="week",columns="scale",values="net").dropna()
        xd=dd[(dd.period==stage)&(dd.bank==bank)&(dd.policy_stop==cap)&(dd.plan==plan)].pivot(index="day",columns="scale",values="net").dropna()
        diff=dataw.prior_median_range-dataw.dollars
        pairs.append(dict(period=stage,bank=bank,policy_stop=cap,plan=plan,comparable_days=len(xd),nominal_days_sum=xd.dollars.sum(),
                          scaled_days_sum=xd.prior_median_range.sum(),known_weeks=len(dataw),nominal_week_median=dataw.dollars.median(),
                          scaled_week_median=dataw.prior_median_range.median(),median_week_change=diff.median(),weeks_improved=(diff>0).sum()))
    for name,df in (("accounts",stats),("weekly",w),("daily",dd),("components",pd.DataFrame(comps)),("paired",pd.DataFrame(pairs))):
        df.to_csv(DEST/(name+".csv"),index=False)
    pd.concat(ledgers).to_parquet(DEST/"ledger.parquet",index=False,compression="zstd")


if __name__=="__main__":run()
