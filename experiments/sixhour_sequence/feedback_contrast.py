"""Compare explicit past results with timing alone, including matched calendar coverage."""
import numpy as np
import pandas as pd

from .dataset import OUT
from .feedback_model import MODES
from .robust_summary import adjacent_bootstrap


def run():
    daily=pd.read_csv(OUT/"feedback_daily.csv")
    weeks=pd.read_csv(OUT/"feedback_weekly.csv")
    raw=pd.read_parquet(OUT/"paths.parquet")
    memory=np.load(OUT/"feedback_stream.npz")
    raw["known_today"]=np.rint(np.expm1(memory["summary"][:,2]))
    rows=[];cells=[]
    for scope in ["first","all"]:
        keep=lambda x:x.scope.eq(scope)&x.arm.eq("4")&x.gate.eq("returned_q25")
        w=weeks[keep(weeks)&weeks.full_calendar];d=daily[keep(daily)]
        for split,p in w.groupby("split"):
            cash=p.pivot(index="week",columns="mode",values="cash")
            day=d[d.split.eq(split)].pivot(index="day",columns="mode",values="cash")
            for left,right in [("full","timing"),("summary","timing"),("full","summary"),("full","permuted")]:
                v=cash[[left,right]].dropna().sort_index()
                dates=day[[left,right]].dropna()
                stat=adjacent_bootstrap(v.to_numpy(),pd.to_datetime(v.index.str.slice(0,10)))
                rows.append(dict(scope=scope,split=split,left=left,right=right,**stat,paired_days=len(dates),
                                 cash_difference=(dates[left]-dates[right]).sum()))
    for mode in MODES:
        p=pd.read_parquet(OUT/("feedback_"+mode+"_pred.parquet"))
        v=raw.merge(p,on=["id","n","day","signal","split"],validate="one_to_one")
        v=v[v.n.eq(1)].copy();v["prior_today"]=np.where(v.known_today>=2,"at_least_two","zero_or_one")
        for (split,prior),g in v.groupby(["split","prior_today"]):
            actual=g.ret.notna()
            cells.append(dict(split=split,mode=mode,prior=prior,events=len(g),known=actual.sum(),
                        brier=np.mean((g.returned[actual]-g.ret[actual])**2),rate=g.ret.mean(),mean_forecast=g.returned.mean(),
                        gate_count=g.returned.ge(g.first_returned_q25).sum()))
    pd.DataFrame(rows).to_csv(OUT/"feedback_paired.csv",index=False)
    pd.DataFrame(cells).to_csv(OUT/"feedback_support_cells.csv",index=False)


if __name__=="__main__":run()
