"""Measure the available clock budget the two-boundary forecast actually selects."""
import numpy as np
import pandas as pd
from .dataset import OUT


def run():
    f=pd.read_parquet(OUT/"poi_range_pairs.parquet")
    f=f[f.horizon.eq("landmark")]
    ledger=pd.read_parquet(OUT/"poi_range_ledger.parquet")
    ledger=ledger[ledger.horizon.eq("landmark")]
    rows=[]
    for (stage,method),g in f.groupby(["stage","method"]):
        for source,v in [("all_proposed",g),("actual_all",g[g.id.isin(ledger[(ledger.stage==stage)&(ledger.method==method)&
             (ledger.gate=="all")].id)]),("actual_filtered",g[g.id.isin(ledger[(ledger.stage==stage)&
             (ledger.method==method)&(ledger.gate=="both_q75")].id)])]:
            for subset,sel in [("all",v),("high",v[v.score.gt(v.gate)]),("other",v[~v.score.gt(v.gate)])]:
                if not len(sel):continue
                for state,h in [("all",sel),("complete",sel[sel.status.eq(2)]),("single",sel[sel.status.eq(1)])]:
                    if not len(h):continue
                    effective=h[h.entry.ge(0)&h.endX.gt(0)]
                    minutes=(h.expiry-h.signal)/60e9
                    first=(effective.entry-effective.signal)/60e9
                    held=(effective.endX-effective.entry)/60e9
                    rows.append(dict(stage=stage,method=method,scope=source,selection=subset,state=state,
                         count=len(h),minutes_median=minutes.median(),minutes_p90=minutes.quantile(.9),
                         first_fill_median=first.median(),holding_median=held.median(),holding_p90=held.quantile(.9),
                         cash_mean=h.pnlX.mean()))
    pd.DataFrame(rows).to_csv(OUT/"poi_range_time.csv",index=False)


if __name__=="__main__":run()
