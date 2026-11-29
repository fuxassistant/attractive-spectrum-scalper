"""Reconcile selected grid executions to independently indexed native bid/ask events."""
import pandas as pd
import numpy as np
from experiments.poi_route_risk.prepare import catalog,quotes
from .charts import V,cases
from .features import OUT,NS


def run():
    data=pd.read_parquet(OUT/"grid9.parquet")
    info={r["date"]:r for r in catalog()}
    checked=[]
    for c in cases().itertuples():
        row=data[(data.decision_ns==c.decision_ns)&(data.side==c.side)].iloc[0]
        t,b,a,seg,_=quotes(info[c.date])
        i=t.searchsorted(c.decision_ns+100_000_000)
        ref=(a if c.side>0 else b)[i]/NS
        j=t.searchsorted(row.end)
        mark=b/NS if c.side>0 else a/NS
        expiry=t[i]+540*NS
        e=t.searchsorted(expiry)
        threshold=(mark[i:e]-c.stop)*c.side<=1e-8
        hit=(mark[i:e]-c.take)*c.side>=-1e-8
        first_stop=np.flatnonzero(threshold)
        first_touch=np.flatnonzero(hit)
        first=min([(t[i+z[0]],reason) for z,reason in ((first_stop,"stop"),(first_touch,"target")) if len(z)]+[(expiry,"timer")])
        sched=expiry if first[1]=="timer" else min(expiry,first[0]+100_000_000)
        expected=t.searchsorted(sched)
        assert j==expected and first[1]==row.base_kind and np.isclose(mark[j],row.base_exit_px)
        assert seg[j]==seg[i]>=0 and t[i]==row.entry_ns and np.isclose(ref,row.entry_px)
        assert np.isclose(c.side*(mark[j]-ref),row.pay)
        checked.append(dict(case_id=c.case_id,decision=c.decision_ns,entry=t[i],exit=t[j],entry_px=ref,
                            exit_px=mark[j],reason=first[1],trigger=first[0],cash=row.pay))
    pd.DataFrame(checked).to_csv(V/"native_reconciliation.csv",index=False)


if __name__=="__main__":
    run()
