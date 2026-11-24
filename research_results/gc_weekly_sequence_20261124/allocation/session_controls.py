"""Check whether feedback by VWAP/session is better than reducing activity everywhere."""
from pathlib import Path
import numpy as np
import pandas as pd
from session_rule import allocate,data,totals,release,evaluate

HERE=Path(__file__).resolve().parent
RUN=HERE.parent


def main():
    d=allocate(data())
    d["confidence"]=(d.p_follow-.5).abs()
    for name in ["clock_threshold","context_threshold"]:
        d[name+"_global"]=d.act
        for j in range(4,44):
            previous=d[d.fold_id.between(max(0,j-8),j-1)]
            now=d.fold_id.eq(j)
            if previous.empty:continue
            fraction=previous[name].ne(0).mean()
            bound=previous.confidence.quantile(1-fraction)
            d.loc[now,name+"_global"]=np.where(d.loc[now,"confidence"]>=bound,d.loc[now,"act"],0)
    native=pd.read_parquet(RUN/"evaluation/release_latency_offers.parquet").set_index("origin_id").loc[d.origin_id]
    ref,_=totals(d,d.act.to_numpy())
    key=d.groupby(["date","phase","base","act","side"],dropna=False).ngroup().to_numpy()
    order=np.argsort(key,kind="stable")
    cut=np.r_[0,np.flatnonzero(np.diff(key[order]))+1,len(key)]
    sig=d.signal_ns.to_numpy()
    rows=[];latency=[];perweek=[]
    for name in ["original","clock_threshold","context_threshold","clock_threshold_global","context_threshold_global"]:
        a=d[name].to_numpy(np.int8)
        w,pos=totals(d,a)
        known=pos.cash.count()
        shuffled,_=release.nulls(sig,d.exit_ns.to_numpy(),d.follow.to_numpy(),d.opp.to_numpy(),a,
                order,cut,d.fold_id.to_numpy(np.int64),44,600)
        residual=w.to_numpy()-shuffled.mean(axis=0)
        l,h=evaluate.ci(residual)
        wl,wh=evaluate.ci(w)
        rows.append(dict(rule=name,asked=np.count_nonzero(a),known=known,net=w.sum(),
            null=shuffled.sum(1).mean(),gain=residual.sum(),lo=l,hi=h,
            empirical_tail=(1+np.sum(shuffled.sum(1)>=w.sum()-1e-10))/601,
            net_lo=wl,net_hi=wh,losing_after_best=w.sum()-w.max()))
        perweek.append(w.rename(name))
        for ms in [50,100,200,500]:
            selected=release.queue(sig,native[f"close_{ms}"].to_numpy(),a)
            r=native.loc[selected,f"cash_{ms}"]
            latency.append(dict(rule=name,ms=ms,admitted=selected.sum(),known=r.count(),net=r.sum(),
                per_filled=r.mean(),one_bad_tick=r.sum()-.1*r.count(),two_bad_ticks=r.sum()-.2*r.count()))
    weeks=pd.concat(perweek,axis=1)
    comparisons=[]
    for name in ["clock_threshold","context_threshold"]:
        for other in ["original",name+"_global"]:
            diff=weeks[name]-weeks[other]
            lo,hi=evaluate.ci(diff)
            comparisons.append(dict(candidate=name,control=other,delta=diff.sum(),lo=lo,hi=hi,
                better_weeks=diff.gt(1e-8).sum(),worse_weeks=diff.lt(-1e-8).sum()))
    pd.DataFrame(rows).to_csv(HERE/"session_matched.csv",index=False)
    pd.DataFrame(latency).to_csv(HERE/"session_latency.csv",index=False)
    pd.DataFrame(comparisons).to_csv(HERE/"session_paired.csv",index=False)
    weeks.to_csv(HERE/"session_weekly.csv")


if __name__=="__main__":main()
