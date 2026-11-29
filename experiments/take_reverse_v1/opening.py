"""First wall: enter, commit to the next signal, or finish. Idle slots keep zero cash."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
import joblib
from .data import inputs, OUT, STATIC, old, V2
from experiments.amplitude_player_v1.account import cohort_dates


def run():
    rows=[]
    for y in [*range(2013,2027),"q1"]:
        _,e,obs,ledger=inputs(y)
        # Ties follow the original mechanical time and event-ID tie break.
        opportunities=e.sort_values(["episode_id","decision_minute","event_id"]).drop_duplicates(["episode_id","decision_minute"]).copy()
        ref=ledger[ledger.arm==0].set_index("event_id")
        g=opportunities.groupby("episode_id")
        opportunities["next_id"]=g.event_id.shift(-1)
        initial=opportunities.drop_duplicates("episode_id").copy()
        initial["enter"]=initial.event_id.map(ref.net)
        initial["wait"]=initial.next_id.map(ref.net)
        stamp=initial.episode_id.map(obs.set_index("episode_id").end_minute)
        reason=initial.episode_id.map(obs.set_index("episode_id").end_reason)
        known_end=(reason!=3)|(stamp>=initial.episode_id+111)
        initial.loc[initial.next_id.isna()&known_end,"wait"]=0.
        rows.append(initial.assign(year=str(y)))
    df=pd.concat(rows,ignore_index=True)
    train=df.year.isin(map(str,range(2013,2022)))&df[["enter","wait"]].notna().all(axis=1)
    x=df[STATIC+["room_after_cost","position_w","signed_drift_12_w","atr_ratio"]]
    targets=df[["enter","wait"]].to_numpy()
    result=df[["episode_id","event_id","next_id","year","enter","wait"]].copy()
    for trees in (8,16):
        model=ExtraTreesRegressor(n_estimators=trees,max_depth=9,min_samples_leaf=40,random_state=183,n_jobs=3)
        model.fit(x[train],targets[train]/(1+df.width[train].to_numpy()[:,None]))
        choice=np.column_stack([np.zeros(len(x)),model.predict(x)]).argmax(axis=1)
        result[f"trees{trees}_action"]=choice
        result[f"trees{trees}"]=np.column_stack([np.zeros(len(x)),targets])[np.arange(len(x)),choice]
        joblib.dump(model,OUT/f"opening{trees}.joblib")
    outer=result[result.year.isin(["2024","2025","2026","q1"])]
    slots=pd.read_parquet(V2/"corridors.parquet").query("role=='day_vwap_active_one_managed'")[["date","episode_id"]]
    book=slots.merge(outer,on="episode_id",how="left",validate="1:1")
    book.to_parquet(OUT/"opening_book.parquet",index=False)
    cohorts=cohort_dates()
    cohorts["q1"]=set(pd.bdate_range("2026-01-01","2026-03-31").strftime("%Y-%m-%d"))
    for year in ("2024","2025"):
        cohorts[year]=set(book.loc[book.date.str.startswith(year),"date"])
    rows=[]
    for name,days in cohorts.items():
        part=book[book.date.isin(days)]
        occupied=part.event_id.notna()
        for policy in ("enter","wait","trees8","trees16"):
            cash=part[policy].where(occupied,0.)
            rows.append(dict(cohort=name,policy=policy,slots=len(part),decisions=occupied.sum(),unknown=cash.isna().sum(),known_net=cash.sum()))
    pd.DataFrame(rows).to_csv(OUT/"opening_summary.csv",index=False)
    print("Opening training episodes",train.sum())

if __name__=="__main__":
    run()
