"""Frequency and tails of the previously trained geometry filter at fixed admissions."""
import numpy as np
import pandas as pd
from .build import OUT,PARENT
from .report import summarize,week_interval
from .controls import trade


def run():
    cal=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    pred=pd.read_parquet(OUT/"predictions.parquet").query("model=='geometry'")
    fills=pd.read_parquet(OUT/"contact_orders.parquet").query("radius==4")
    frame=fills.merge(pred[["id","prob"]],on="id",validate="many_to_one")
    info=pd.read_parquet(OUT/"signals.parquet").query("bank=='clock' and radius==4 and mode=='turn2'")
    frame=frame.merge(info[["id","remain","kind","clock"]],on="id",validate="many_to_one")
    edges=info.loc[info.split=="train","remain"].quantile([.25,.5,.75]).to_numpy()
    rows=[]
    matched=[]
    fragments=[]
    for cap,group in frame.groupby("cap"):
        for split,g in group.groupby("split"):
            dates=cal.loc[cal.split==split,"day"]
            strict=None
            for quantile in (.75,.5,.25,0.):
                threshold=pred.loc[pred.split=="train","prob"].quantile(quantile) if quantile else -1.
                part=g[g.prob>=threshold]
                stat,ledger,daily=summarize(part,dates)
                if np.isinf(cap):
                    for key in ("kind","clock"):
                        for value,h in ledger.groupby(key):
                            fragments.append(dict(split=split,quantile=quantile,group=key,value=value,
                                fills=len(h),resolved=h.pnl.count(),settled=h.pnl.sum()))
                if strict is None: strict=daily.net
                diff=(daily.net-strict).dropna()
                lo,hi,_=week_interval(diff)
                rows.append(dict(split=split,cap=cap,quantile=quantile,two=(daily.attempts>=2).sum(),
                    three=(daily.attempts>=3).sum(),days=len(dates),increment=diff.sum(),paired_days=len(diff),
                    increment_lo=lo,increment_hi=hi,**stat))
                if quantile==.25 and np.isinf(cap) and split!="train":
                    s=g.sort_values(["signal","id"]).reset_index(drop=True)
                    ordered=sorted(dates)
                    ds=pd.Categorical(s.day,categories=ordered).codes.astype("int64")
                    args=(ds,s.signal.to_numpy(),s.end.to_numpy(),s.pnl.to_numpy())
                    flag=(s.prob>=threshold).to_numpy()
                    strata=s.groupby([s.day,np.searchsorted(edges,s.remain)]).indices
                    ixlist=[ix for ix in strata.values() if 0<flag[ix].sum()<len(ix)]
                    rng=np.random.default_rng(804905)
                    null=[]
                    for _ in range(500):
                        other=flag.copy()
                        for ix in ixlist: other[ix]=rng.permutation(flag[ix])
                        null.append(trade(*args,other,len(ordered))[0])
                    null=np.array(null)
                    real,_=trade(*args,flag,len(ordered))
                    known=np.isfinite(real)&np.isfinite(null).all(axis=0)
                    contrast=pd.Series(real[known]-null[:,known].mean(axis=0),index=np.array(ordered)[known])
                    ci=week_interval(contrast)
                    matched.append(dict(split=split,days=known.sum(),actual=real[known].sum(),
                        random=null[:,known].sum(axis=1).mean(),low=ci[0],high=ci[1]))
    pd.DataFrame(rows).to_csv(OUT/"activity.csv",index=False)
    pd.DataFrame(matched).to_csv(OUT/"activity_placebo.csv",index=False)
    pd.DataFrame(fragments).to_csv(OUT/"activity_fragments.csv",index=False)


if __name__=="__main__":
    run()
