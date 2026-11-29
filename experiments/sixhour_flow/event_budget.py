"""Causal participation thresholds based on prior scored trading days."""
import numpy as np
import pandas as pd
from .features import OUT
from .models import partition
from .event_models import read
from .event_eval import scored,expand


def gates(f,rank,cash):
    dates=f.date.to_numpy()
    days=np.unique(dates)
    fractions=(.90,.95,.98)
    gates={f"q{int(q*100)}":np.full(len(f),False) for q in fractions}
    gates["paid_bin"]=np.full(len(f),False)
    gates["paid_bin_shrunk"]=np.full(len(f),False)
    diag=[]
    for j,day in enumerate(days):
        past=(dates<day)&(dates>=days[max(0,j-40)])
        today=dates==day
        if j<15 or past.sum()<1000:
            continue
        edges=np.unique(np.quantile(rank[past],[.5,.75,.9,.95,.98]))
        bins=np.searchsorted(edges,rank,side="right")
        for q in fractions:
            boundary=max(0.,np.quantile(rank[past],q))
            gates[f"q{int(q*100)}"][today]=rank[today]>boundary
            diag.append(dict(day=day,method=f"q{int(q*100)}",bin=-1,support=past.sum(),threshold=boundary))
        for b in np.unique(bins[today]):
            members=past&(bins==b)&np.isfinite(cash)
            sample=pd.DataFrame({"day":dates[members],"net":cash[members]})
            byday=sample.groupby("day").net.mean()
            if len(sample)<75 or len(byday)<8:
                continue
            active=today&(bins==b)&(rank>0)
            edge=byday.mean()
            stderr=byday.std()/np.sqrt(len(byday))
            gates["paid_bin"][active]=edge>0.
            gates["paid_bin_shrunk"][active]=edge>.5*stderr
            diag.append(dict(day=day,method="paid_bin",bin=b,support=len(sample),threshold=edge,stderr=stderr))
    return gates,diag


def run():
    f=read().merge(pd.read_parquet(OUT/"event_ridge.parquet"),on="uid",validate="one_to_one")
    f["split"]=f.date.map(partition)
    days=sorted(f.date.unique())
    stats=[];weeks=[];diags=[]
    for model in ("geometry","full"):
        for arm in ("fixed","runner"):
            for fit in ("day","week"):
                a=f[f"{model}_with_{arm}_{fit}"].to_numpy()
                b=f[f"{model}_against_{arm}_{fit}"].to_numpy()
                rank=np.maximum(a,b)
                chosen=a>=b
                cash=np.where(chosen,f[f"y_with_{arm}_100_cash"],f[f"y_against_{arm}_100_cash"])
                admit,notes=gates(f,rank,cash)
                diags.extend(dict(n,model=model,arm=arm,fit=fit) for n in notes)
                for method,ok in admit.items():
                    meta=dict(model=model,fit=fit,arm=arm,control=method,lat=100)
                    d,tr=scored(f,chosen,arm,100,np.where(ok,rank,-np.inf),days)
                    rr,ww=expand(d,tr,meta)
                    stats.extend(rr);weeks.extend(ww)
    pd.DataFrame(stats).to_csv(OUT/"budget_accounts.csv",index=False)
    pd.concat(weeks).to_csv(OUT/"budget_weeks.csv",index=False)
    pd.DataFrame(diags).to_parquet(OUT/"budget_prior_thresholds.parquet",index=False)


if __name__=="__main__":
    run()
