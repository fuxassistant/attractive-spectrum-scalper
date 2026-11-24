"""How much outer economic evidence comes from one extreme day or one high-activity week?"""
from pathlib import Path
import numpy as np
import pandas as pd
from session_rule import allocate,data,totals

HERE=Path(__file__).resolve().parent
RUN=HERE.parent


def main():
    d=pd.read_parquet(RUN/"evaluation/ledger.parquet")
    offers=d.groupby("date").size().sort_values(ascending=False)
    dense=offers.head(5).index
    common=d[d.common].copy()
    ledgers={"mechanical":(common,common.follow)}
    for key,family,var in [("mamba","mamba","mamba_core"),("lstm","lstm","base")]:
        pred=pd.read_parquet(RUN/family/"predictions.parquet",columns=["origin_id","variant","p_follow"])
        g=common.merge(pred[pred.variant==var],on="origin_id",validate="one_to_one")
        ledgers[key]=(g,np.where(g.p_follow>=.5,g.follow,g.opp))
    g=allocate(data())
    for name in ["original","context_threshold"]:
        _,k=totals(g,g[name].to_numpy())
        ledgers[name]=(k,k.cash)
    result=[];daily=[]
    for name,(source,cash) in ledgers.items():
        frame=source[["date","week"]].assign(cash=np.asarray(cash))
        by=frame.groupby(["week","date"]).cash.agg(["count","sum"]).reset_index()
        week=by.groupby("week")["sum"].sum()
        high=by.loc[by["sum"].idxmax()];low=by.loc[by["sum"].idxmin()]
        active=by.date.isin(dense)
        f=frame.cash.dropna()
        within=f.abs().le(4)
        result.append(dict(rule=name,known=len(f),net=f.sum(),best_day=high.date,best_day_net=high["sum"],
            worst_day=low.date,worst_day_net=low["sum"],minus_best_day=f.sum()-high["sum"],
            minus_worst_day=f.sum()-low["sum"],minus_best_week=f.sum()-week.max(),
            minus_worst_week=f.sum()-week.min(),dense5_trades=by.loc[active,"count"].sum(),
            dense5_net=by.loc[active,"sum"].sum(),net_other_days=by.loc[~active,"sum"].sum(),
            within4=f[within].sum(),outside4=f[~within].sum(),fraction_outside=(~within).mean()))
        daily.append(by.assign(rule=name,one_of_five_highest_counts=active))
    pd.DataFrame(result).to_csv(HERE/"concentration.csv",index=False)
    pd.concat(daily).to_parquet(HERE/"independent_dates.parquet",index=False)


if __name__=="__main__":main()
