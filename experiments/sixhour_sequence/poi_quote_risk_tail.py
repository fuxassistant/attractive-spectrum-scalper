"""Measure what the fixed risk veto removes from the baseline's paid payoff distribution."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .dataset import OUT
from .evaluate import select_account
from .macro_compute import calendar
from .poi_quote_risk_accounts import systems
from .poi_quote_risk_fit import FLOOR,TARGETS


def run():
    data=pd.read_parquet(OUT/"poi_quote_risk_data.parquet")
    forecast=pd.read_parquet(OUT/"poi_quote_risk_predictions.parquet")
    pick=forecast[forecast.target.eq(TARGETS[0]) & forecast.model.eq("main") &
                  forecast.cadence.eq("frozen") & forecast.day.ge(FLOOR)]
    f=data.merge(pick[["id","stage","p","gate","actual"]],on=["id","stage"],validate="one_to_one")
    f["blackout"]=f.p.gt(f.gate)
    years=calendar()
    years=years[years.day.ge(FLOOR)]
    table=[];inside=[]
    for stage,g in f.groupby("stage"):
        for split,one in [("all",g),*list(g.groupby("split"))]:
            for bound,part in [("all",one),("at_least_10s",one[one.deadline-one.signal>=10e9]),
                               ("under_10s",one[one.deadline-one.signal<10e9])]:
                observed=part.dropna(subset=["actual","p"])
                auc=roc_auc_score(observed.actual,observed.p) if observed.actual.nunique()>1 else np.nan
                inside.append(dict(stage=stage,split=split,bound=bound,rows=len(part),evaluated=len(observed),
                              peaks=observed.actual.sum(),auc=auc))
    for system,(stage,t) in systems().items():
        t=t[t.day.ge(FLOOR)]
        paid,_=select_account(t,years.day,"X")
        m=t.merge(f[f.stage.eq(stage)][["id","split","p","blackout","actual",TARGETS[0],"fill_spread","actual_roundtrip"]],
                  on="id",validate="one_to_one")
        m["baseline_executed"]=m.id.isin(paid.id)
        for scope,z in [("all_proposed",m),("baseline_executed",m[m.baseline_executed])]:
            for split,v in [("all",z),*list(z.groupby("split"))]:
                for gate,c in v.groupby("blackout"):
                    p=c.pnlX.dropna()
                    wins=p[p>0];losses=p[p<0]
                    table.append(dict(system=system,scope=scope,split=split,blocked=gate,decisions=len(c),
                         paid_known=len(p),pnl_mean=p.mean(),pnl_median=p.median(),pnl_sum=p.sum(),
                         p05=p.quantile(.05),p95=p.quantile(.95),min_cash=p.min(),max_cash=p.max(),
                         wins=len(wins),losses=len(losses),mean_gain=wins.mean(),mean_loss=losses.mean(),
                         median_native_future_danger=c[TARGETS[0]].median(),median_spread_open=c.fill_spread.median(),
                         median_actual_roundtrip=c.actual_roundtrip.median(),stress_rate=c.actual.mean()))
    pd.DataFrame(table).to_csv(OUT/"poi_quote_risk_payoff_tail.csv",index=False)
    pd.DataFrame(inside).to_csv(OUT/"poi_quote_risk_horizon_coverage.csv",index=False)


if __name__=="__main__":run()
