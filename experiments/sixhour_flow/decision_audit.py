"""Explain the sign-selection hurdle on already frozen native cash alternatives."""
import numpy as np
import pandas as pd
from .features import OUT
from .event_models import read
from .models import partition
from .evaluate import ledger


def run():
    f=read().merge(pd.read_parquet(OUT/"event_ridge.parquet",columns=["uid","full_with_fixed_day","full_against_fixed_day"]),on="uid",validate="one_to_one")
    f["with_cash"]=f.y_with_fixed_100_cash;f["against_cash"]=f.y_against_fixed_100_cash
    f["support"]=np.where(f[["with_cash","against_cash"]].notna().all(axis=1),0.,np.nan)
    f["release"]=np.maximum(f.y_deadline,f.decision_ns+350_000_000)+350_000_000
    f["rank"]=np.maximum(f.full_with_fixed_day,f.full_against_fixed_day)
    f["chose_with"]=f.full_with_fixed_day>=f.full_against_fixed_day
    dates=sorted(f.date.unique());_,slots=ledger(f,f["rank"].to_numpy(),"support","release",dates)
    result=[]
    for label,p in (("all_offers",f),("frozen_slots",f.set_index("uid").loc[slots.uid].reset_index())):
        for split,g in p.groupby(p.date.map(partition)):
            known=g.dropna(subset=["with_cash","against_cash"])
            a=known.with_cash.to_numpy();b=known.against_cash.to_numpy();dec=known.chose_with.to_numpy()
            cheap=np.minimum(a,b);rich=np.maximum(a,b);span=rich-cheap;pay=np.where(dec,a,b)
            equal=np.isclose(a,b,atol=.000001);good=np.isclose(pay,rich,atol=.000001)
            accuracy=good[~equal].mean();weighted=(span*good).sum()/span.sum()
            need=-cheap.sum()/span.sum()
            assert np.isclose(pay.sum(),cheap.sum()+weighted*span.sum())
            result.append(dict(panel=label,split=split,n=len(g),known=len(known),either_positive=np.mean(rich>1e-8),
                        both_positive=np.mean(cheap>1e-8),both_negative=np.mean(rich< -1e-8),ties=equal.mean(),
                        mean_chosen=pay.mean(),mean_coin=(a+b).mean()/2,mean_worst=cheap.mean(),mean_best_hindsight=rich.mean(),
                        raw_correct=accuracy,weighted_correct=weighted,weighted_breakeven=need,
                        width=np.mean(span),shortfall_per_attempt=(need-weighted)*np.mean(span)))
    pd.DataFrame(result).to_csv(OUT/"sign_hurdle.csv",index=False)


if __name__=="__main__":run()
