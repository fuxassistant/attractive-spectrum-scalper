"""Choose at the initial $2 departure whether to wait for a $4 departure and reversal."""
import numpy as np
import pandas as pd
from .study import OUT,book,week_interval


def run():
    x=pd.read_parquet(OUT/"known_states.parquet").query("stage=='leave'").copy()
    four=pd.read_parquet(OUT/"repeated_four.parquet")[["id","delay","delay_sig","delay_end"]]
    four=four.astype({"delay_sig":"Int64","delay_end":"Int64"})
    four=four.rename(columns={c:c+"_4" for c in four if c!="id"})
    x=x.merge(four,on="id",how="left",validate="one_to_one",indicator=True)
    missing=x["_merge"]=="left_only"
    x.loc[missing,["delay_4","delay_sig_4","delay_end_4"]]=[0.,-1,-1]
    x=x.astype({"delay_sig_4":"int64","delay_end_4":"int64"})
    days=pd.read_csv(OUT/"sessions.csv")
    high=x.range5>=x.loc[x.split=="train","range5"].quantile(.75)
    rows=[]
    for split,g in x.groupby("split"):
        dates=days.loc[days.split==split,"day"]
        for scope,part in [("first",g[g.n==1]),("all",g)]:
            ref=None
            for name,where in [("always2",np.zeros(len(part),bool)),("losses",part.loss2),
                    ("fast_market",high.loc[part.index]),("always4",np.ones(len(part),bool))]:
                m=part.copy()
                for c in ("delay","delay_sig","delay_end"):
                    m[c]=m[c].where(~np.asarray(where),m[c+"_4"])
                led=book(m,np.full(len(m),"delay",dtype=object))
                daily=led.groupby("day").pnl.agg(["sum","count","size"]).reindex(dates,fill_value=0)
                net=daily["sum"].where(daily["size"]==daily["count"])
                if ref is None: ref=net
                delta=(net-ref).dropna()
                lo,hi,_=week_interval(delta)
                rows.append(dict(split=split,scope=scope,policy=name,waiting_for_4=np.count_nonzero(where),origins=len(m),
                    orders=len(led),complete_days=net.count(),cash=net.sum(min_count=len(dates)),settled_days=net.sum(),
                    delta=delta.sum(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"depth_policy.csv",index=False)


if __name__=="__main__":
    run()
