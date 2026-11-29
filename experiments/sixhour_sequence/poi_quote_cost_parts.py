"""Identify spread and directional midpoint components of the same pair of native fills."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .dataset import OUT
from .poi_quote_risk_fit import FLOOR, fit_probability, matrices, to_binary


def run():
    books=pd.read_parquet(OUT/"poi_quote_risk_data.parquet")
    legs=pd.read_parquet(OUT/"poi_quote_legs.parquet")
    data=books.merge(legs[["id","stage","near_future_drift","near_future_neutral","near_future_toward","near_future_away"]],
                     on=["id","stage"],validate="one_to_one")
    np.testing.assert_allclose(data.near_future_toward,data.actual_roundtrip,atol=1e-7,equal_nan=True)
    np.testing.assert_allclose((data.near_future_toward+data.near_future_away)/2,data.near_future_neutral)
    results=[]
    for stage,g in data.groupby("stage"):
        prior=g.day.lt(FLOOR).to_numpy()
        x=matrices(g)
        drift=g.near_future_drift.to_numpy()
        modes={"expensive_neutral":g.near_future_neutral.to_numpy(),
            "expensive_against_previous_side":g.near_future_away.to_numpy(),
            "absolute_mid_move":abs(drift),"adverse_mid_move":-drift}
        tasks={target:(to_binary(v,np.nanquantile(v[prior],.9)),float(np.nanquantile(v[prior],.9)))
               for target,v in modes.items()}
        tasks["side_given_mid_moves_one_tick"]=(np.where(abs(drift)>=.1-1e-8,drift>0,np.nan),.1)
        for target,(y,cutoff) in tasks.items():
            for model in ["current_spread","main","flicker"]:
                p,n=fit_probability(x[model],y,prior)
                for split,which in [("all",~prior),*[(s,g.split.eq(s).to_numpy() & ~prior) for s in g.loc[~prior,"split"].unique()]]:
                    done=which & np.isfinite(y) & np.isfinite(p)
                    yy,pp=y[done],p[done]
                    if not len(yy):continue
                    results.append(dict(stage=stage,target=target,model=model,split=split,cutoff=cutoff,
                        trained=n,done=len(yy),positive=yy.sum(),frequency=yy.mean(),
                        auc=roc_auc_score(yy,pp) if len(np.unique(yy))>1 else np.nan,
                        brier=np.mean((pp-yy)**2),reference_brier=np.mean((np.nanmean(y[prior])-yy)**2)))
    pd.DataFrame(results).to_csv(OUT/"poi_quote_cost_parts.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):run()
