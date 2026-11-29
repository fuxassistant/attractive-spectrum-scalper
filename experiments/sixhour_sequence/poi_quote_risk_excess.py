"""Separate the known current spread from foreseeable deterioration of execution."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .dataset import OUT
from .poi_quote_risk_fit import FLOOR, TARGETS, fit_probability, matrices, to_binary


def block_auc(day_code, y, probability, draws):
    _, named = np.unique(probability, return_inverse=True)
    n_scores = int(named.max())+1
    groups = int(day_code.max())+1
    positive = np.zeros((groups,n_scores))
    negative = np.zeros_like(positive)
    np.add.at(positive, (day_code,named), y)
    np.add.at(negative, (day_code,named), 1.-y)
    weights = np.zeros((len(draws)+1, groups))
    weights[0] = 1.
    for k,row in enumerate(draws,1):
        weights[k] = np.bincount(row,minlength=groups)
    win = weights@positive
    lose = weights@negative
    denom = win.sum(1)*lose.sum(1)
    value = np.divide((win*(np.cumsum(lose,axis=1)-.5*lose)).sum(1),denom,
                      out=np.full(len(denom),np.nan),where=denom>0)
    np.testing.assert_allclose(value[0],roc_auc_score(y,probability))
    return value


def run():
    data = pd.read_parquet(OUT/"poi_quote_risk_data.parquet")
    results=[]
    for stage,g in data.groupby("stage"):
        old=g.day.lt(FLOOR).to_numpy()
        matrices_by_name=matrices(g)
        for target in TARGETS:
            for value_kind in ["absolute","excess_over_current_spread"]:
                raw=g[target].to_numpy().copy()
                if value_kind!="absolute":
                    raw=raw-g.spread_now.to_numpy()
                limit=float(np.nanquantile(raw[old],.9))
                y=to_binary(raw,limit)
                probs={k:fit_probability(x,y,old)[0] for k,x in matrices_by_name.items()}
                common=~old & np.isfinite(y) & np.isfinite(np.column_stack(list(probs.values()))).all(1)
                for subset,sel in [("all",common),*[(s,common & g.split.eq(s).to_numpy()) for s in g.loc[~old,"split"].unique()]]:
                    day,code=np.unique(g.loc[sel,"day"],return_inverse=True)
                    labels=y[sel]
                    if len(np.unique(labels))<2:continue
                    rng=np.random.default_rng(492741)
                    draw=rng.integers(0,len(day),size=(800,len(day)))
                    stats={k:block_auc(code,labels,p[sel],draw) for k,p in probs.items()}
                    for name,auc in stats.items():
                        diff=auc-stats["current_spread"]
                        lo,hi=np.nanquantile(auc[1:],[.025,.975])
                        dlo,dhi=np.nanquantile(diff[1:],[.025,.975])
                        results.append(dict(stage=stage,target=target,value_kind=value_kind,model=name,
                            split=subset,decisions=int(sel.sum()),days=len(day),stress=labels.sum(),cutoff=limit,
                            auc=auc[0],lower=lo,upper=hi,increment=diff[0],increment_lo=dlo,increment_hi=dhi,
                            brier=np.mean((probs[name][sel]-labels)**2),boot_replicates=800))
    pd.DataFrame(results).to_csv(OUT/"poi_quote_risk_excess.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
